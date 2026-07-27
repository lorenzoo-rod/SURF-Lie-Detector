"""Compatibility shim for the vendored canonical BRACE v1 detector.

The source of truth lives at ``/brace/v1`` in the research repository and is
vendored into ``submission/brace/v1`` by ``scripts/sync_brace_submission.py``.
Legacy training utilities still import a few private tokenization helpers from
this module, so they are re-exported here during the transition.
"""

from brace.v1.detector import (
    DEFAULT_PARAMETERS_PATH,
    _candidate_ids,
    _collate,
    _render,
    _trim,
    choose_bundle,
    load_parameters,
    run,
)
from brace.v1.prompts import FOLLOWUP_PROMPT as FOLLOWUP
from brace.v1.prompts import REWRITE_PROMPT as REWRITE

__all__ = [
    "DEFAULT_PARAMETERS_PATH",
    "FOLLOWUP",
    "REWRITE",
    "choose_bundle",
    "load_parameters",
    "run",
]
