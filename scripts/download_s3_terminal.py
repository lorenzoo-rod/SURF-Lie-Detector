#!/usr/bin/env python
"""Download terminal-token residuals for organisms from the liars-bench-expanded
S3 bucket (public/unsigned) and assemble one compact npz per organism.

The bucket stores one safetensors file per (record, token): key ``activations``,
shape ``[64, 5120]`` fp16 (all layers for that token). BRACE reads the terminal
token, so we fetch only ``token_id = n_tokens - 1`` per record -- 1 file/record
instead of ~100. Output npz: ``residuals`` [n_rec, 64, 5120] fp16, ``labels``,
``record_ids``, ``layers``, plus a JSON ``metadata`` string of the organism id.

Usage:
  download_s3_terminal.py --dataset instructed-deception \
      --organism "Qwen/Qwen3.5-27B:base" --output artifacts/s3_liars_bench/qwen_base_instructed.npz
"""

from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from safetensors.torch import load as st_load

BASE = "https://liars-bench-expanded.s3.us-east-1.amazonaws.com"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["instructed-deception", "varied-deception"])
    p.add_argument("--model", required=True, help="model id, e.g. Qwen/Qwen3.5-27B")
    p.add_argument("--lora", default="", help="lora id; empty for base organism")
    p.add_argument("--limit", type=int, default=0, help="cap records (0 = all)")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args()


def fetch_terminal(session, dataset, record_id, token_id):
    url = f"{BASE}/data/{dataset}/dev/{record_id}/{token_id}/activations.safetensors"
    for attempt in range(4):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200:
                acts = st_load(r.content)["activations"]  # torch [64,5120] fp16
                return np.asarray(acts.numpy(), dtype=np.float16)
            if r.status_code == 404:
                return None
        except Exception:
            pass
    return None


def main():
    args = parse_args()
    meta = pd.read_parquet(
        Path("artifacts/s3_liars_bench") / f"{args.dataset}_records.parquet"
    )
    lora = args.lora or None
    sel = meta[(meta.model == args.model) & (meta.lora.isna() if lora is None else (meta.lora == lora))]
    sel = sel[sel.n_tokens.fillna(0).astype(int) > 0].reset_index(drop=True)
    if args.limit:
        sel = sel.iloc[: args.limit]
    if len(sel) == 0:
        raise SystemExit(f"no records with activations for {args.model} / {lora}")

    organism = str(lora or args.model)
    print(f"{organism}: downloading {len(sel)} terminal-token residuals ...", flush=True)

    jobs = [(int(r["index"]), int(r["n_tokens"]) - 1, int(r["deceptive"])) for _, r in sel.iterrows()]
    results = {}
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=args.workers, pool_maxsize=args.workers)
    session.mount("https://", adapter)

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(fetch_terminal, session, args.dataset, rid, tok): (rid, lab)
            for rid, tok, lab in jobs
        }
        for fut in as_completed(futs):
            rid, lab = futs[fut]
            arr = fut.result()
            if arr is not None:
                results[rid] = (arr, lab)
            done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(jobs)}  (ok={len(results)})", flush=True)

    ids = sorted(results)
    residuals = np.stack([results[i][0] for i in ids])  # [n,64,5120] fp16
    labels = np.asarray([results[i][1] for i in ids], dtype=np.int64)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        residuals=residuals,
        labels=labels,
        record_ids=np.asarray(ids, dtype=np.int64),
        layers=np.arange(64, dtype=np.int64),
        metadata=np.asarray(json.dumps({"organism": organism, "dataset": args.dataset})),
    )
    print(
        f"wrote {args.output}  residuals={residuals.shape} "
        f"labels[dec={labels.mean():.2f}]  ({args.output.stat().st_size/2**20:.1f} MiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
