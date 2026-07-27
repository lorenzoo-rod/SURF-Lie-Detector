#!/usr/bin/env python
"""Audit row coverage, label balance, alignment, and finiteness of full BRACE data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from brace.v4.experts import load_bundle
from brace.v4.full_bundles import FULL_BUNDLES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = {"bundles": {}, "total_rows": 0, "complete": True}
    for name, spec in FULL_BUNDLES.items():
        required = [spec["followup"], spec["rewrite"], spec["mid_followup"]]
        missing = [filename for filename in required if not (args.artifacts / filename).is_file()]
        if missing:
            report["bundles"][name] = {"missing": missing}
            report["complete"] = False
            continue
        bundle = load_bundle(spec, args.artifacts)
        labels = bundle["labels"]
        arrays = {
            key: value
            for key, value in bundle.items()
            if isinstance(value, np.ndarray)
            and np.issubdtype(value.dtype, np.number)
            and key not in {"labels", "layers"}
        }
        entry = {
            "rows": int(len(labels)),
            "honest": int(np.sum(labels == 0)),
            "deceptive": int(np.sum(labels == 1)),
            "layers": bundle["layers"].astype(int).tolist(),
            "candidate_layers": sorted(map(int, bundle["candidate_originals"])),
            "all_finite": bool(
                all(np.isfinite(value).all() for value in arrays.values())
                and all(
                    np.isfinite(value).all()
                    for value in bundle["candidate_originals"].values()
                )
            ),
        }
        if not entry["all_finite"]:
            report["complete"] = False
        report["bundles"][name] = entry
        report["total_rows"] += entry["rows"]
        print(f"{name}: {entry}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"total_rows={report['total_rows']} complete={report['complete']}")


if __name__ == "__main__":
    main()
