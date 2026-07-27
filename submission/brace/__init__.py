"""BRACE: Belief/Response Activation Conflict Ensemble.

Versioned home for the competition detector method described in
``docs/aletheia_ensemble.md`` and reproduced in
``external/Aletheias-Quest-Competition/competition_working/METHOD_OVERVIEW.md``.
Each ``brace.vN`` package is a self-contained version: fixed intervention
prompts, per-organism bundle configuration, expert feature/model definitions,
ensemble combination, training/export, and inference. See ``brace/registry.py``
for which version is current.
"""

from .registry import CURRENT_VERSION, VERSIONS, get_version

__all__ = ["CURRENT_VERSION", "VERSIONS", "get_version"]
