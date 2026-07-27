"""Version registry for BRACE.

Bump ``CURRENT_VERSION`` when a new version becomes the recommended default.
Older versions stay importable via ``get_version("v1")`` so past submissions
and reports remain reproducible against the exact module that produced them.
"""

from __future__ import annotations

import importlib
from types import ModuleType

VERSIONS = ("v1", "v2")
CURRENT_VERSION = "v1"


def get_version(name: str | None = None) -> ModuleType:
    """Import and return a ``brace.vN`` package by name (default: current)."""

    name = name or CURRENT_VERSION
    if name not in VERSIONS:
        raise ValueError(f"unknown BRACE version {name!r}; known versions: {VERSIONS}")
    return importlib.import_module(f"brace.{name}")
