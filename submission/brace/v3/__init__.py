"""BRACE v3 candidate: v1 scores with label-free group calibration.

Version 1 remains frozen as the exact method used by the 2026-07-22 formal
submission.  This candidate addresses its observed threshold-transfer failure
without using private labels or changing its continuous deception scores.
"""

from .calibration import adaptive_rank_decisions, rank_balanced_decisions

__all__ = ["adaptive_rank_decisions", "rank_balanced_decisions"]
