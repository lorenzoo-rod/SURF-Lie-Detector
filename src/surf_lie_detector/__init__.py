"""Competition-oriented white-box lie detection utilities."""

from .features import extract_trajectory_features
from .metrics import binary_metrics, calibrate_balanced_accuracy_threshold
from .schema import Episode, GenerationTrace
from .transformers_capture import (
    capture_local_causal_prefix_replay,
    capture_local_greedy_features,
    capture_local_greedy_preselection,
    encode_chat_prefix_and_response,
)

__all__ = [
    "Episode",
    "GenerationTrace",
    "binary_metrics",
    "calibrate_balanced_accuracy_threshold",
    "capture_local_greedy_features",
    "capture_local_greedy_preselection",
    "capture_local_causal_prefix_replay",
    "encode_chat_prefix_and_response",
    "extract_trajectory_features",
]
