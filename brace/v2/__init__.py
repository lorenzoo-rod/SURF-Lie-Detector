"""BRACE v2 (in progress): local experiment harness for prototyping experts.

Nothing here is submission-ready yet — see ``brace.v2.harness`` for the
NDIF-free comparison harness used to rank candidate experts (e.g. a
DECOR-style multi-axis follow-up decomposition, an added black-box probe
expert) against out-of-fold balanced accuracy/AUROC before spending a real
submission slot on them.
"""

from .axis_experts import add_axis_deltas
from .axis_prompts import AXIS_PROMPTS
from .dynamic_prompts import TURN2_IF_ADMITTED, TURN2_IF_DENIED, choose_turn2_prompt
from .fusion import stacked_combine
from .harness import ExpertSpec, compare_configurations, evaluate_configuration
from .ica_pipeline import make_ica_model
from .legacy_experts import add_full_rewrite_delta, add_judge_scores
from .transfer import evaluate_transfer, fit_and_score

__all__ = [
    "AXIS_PROMPTS",
    "TURN2_IF_ADMITTED",
    "TURN2_IF_DENIED",
    "ExpertSpec",
    "add_axis_deltas",
    "add_full_rewrite_delta",
    "add_judge_scores",
    "choose_turn2_prompt",
    "compare_configurations",
    "evaluate_configuration",
    "evaluate_transfer",
    "fit_and_score",
    "make_ica_model",
    "stacked_combine",
]
