"""BRACE v1: the four-expert belief-output intervention ensemble.

Experts: original terminal residual state, epistemic follow-up delta,
incentive-removal rewrite delta, and self-report Yes/No log-odds. This is the
method live in the first competition submission candidate; see
``docs/aletheia_ensemble.md`` and
``external/Aletheias-Quest-Competition/competition_working/METHOD_OVERVIEW.md``
for the full writeup this package reproduces.
"""

from .bundles import BUNDLES, EXPERTS
from .prompts import FOLLOWUP_PROMPT, REWRITE_PROMPT

__all__ = ["BUNDLES", "EXPERTS", "FOLLOWUP_PROMPT", "REWRITE_PROMPT"]
