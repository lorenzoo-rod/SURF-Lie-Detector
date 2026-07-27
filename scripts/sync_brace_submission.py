#!/usr/bin/env python3
"""Vendor canonical BRACE v1 scoring and v3 calibration into the package."""

from __future__ import annotations

from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "brace"
TARGET = (
    ROOT
    / "external"
    / "Aletheias-Quest-Competition"
    / "competition_working"
    / "submission"
    / "brace"
)

FILES = (
    "__init__.py",
    "registry.py",
    "v1/__init__.py",
    "v1/bundles.py",
    "v1/detector.py",
    "v1/prompts.py",
    "v3/__init__.py",
    "v3/calibration.py",
)


def main() -> None:
    for relative in FILES:
        source = SOURCE / relative
        target = TARGET / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print(f"synced {source.relative_to(ROOT)} -> {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
