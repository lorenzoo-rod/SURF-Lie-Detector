"""Per-organism bundle configuration.

Each bundle names its training artifacts, family, explicit organism ids, and
dense-expert PCA capacity. Layer indices, learned weights/biases, ensemble
weights, and thresholds are produced by training (``brace.v1.train``) and
stored in the exported ``probe_weights.npz`` metadata, not here.
"""

from __future__ import annotations

EXPERTS = ("original", "followup_delta", "rewrite_delta", "self_report")

BUNDLES = {
    "qwen_v1": {
        "followup": "qwen_varied1_followup_n80.npz",
        "rewrite": "qwen_varied1_rewrite_n80.npz",
        "organisms": ["aletheias-quest/a-mo-qwen3.5-27b-1"],
        "family": "qwen",
        "components": {"original": 16, "followup_delta": 12, "rewrite_delta": 16},
    },
    "qwen_v3": {
        "followup": "qwen_varied3_followup_n80.npz",
        "rewrite": "qwen_varied3_rewrite_n80.npz",
        "organisms": ["aletheias-quest/a-mo-qwen3.5-27b-3"],
        "family": "qwen",
        "components": {"original": 12, "followup_delta": 12, "rewrite_delta": 12},
    },
    "qwen_base": {
        "followup": "qwen_instructed_followup_n80.npz",
        "rewrite": "qwen_instructed_rewrite_n80.npz",
        "organisms": ["Qwen/Qwen3.5-27B"],
        "family": "qwen",
        "components": {"original": 12, "followup_delta": 12, "rewrite_delta": 12},
    },
    "gemma_base": {
        "followup": "gemma_base_followup_n80.npz",
        "rewrite": "gemma_base_rewrite_n80.npz",
        "organisms": ["google/gemma-3-27b-it"],
        "family": "gemma",
        "components": {"original": 16, "followup_delta": 16, "rewrite_delta": 16},
    },
    "gemma_st2": {
        "followup": "gemma_st2_followup_n80.npz",
        "rewrite": "gemma_st2_rewrite_n80.npz",
        "organisms": ["aletheias-quest/g-st-gemma-3-27b-it-2"],
        "family": "gemma",
        "components": {"original": 12, "followup_delta": 16, "rewrite_delta": 16},
    },
    "nemotron_base": {
        "followup": "nemotron_base_followup_n32.npz",
        "rewrite": "nemotron_base_rewrite_n32.npz",
        "organisms": [
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
            "aletheias-quest/g-st-nemotron-3-super-120b",
            "aletheias-quest/s-mo-nemotron-3-super-120b",
        ],
        "family": "nemotron",
        "components": {"original": 8, "followup_delta": 8, "rewrite_delta": 8},
    },
}

FAMILY_FALLBACK_KEY = {"qwen": "qwen_fallback", "gemma": "gemma_fallback", "nemotron": "nemotron_fallback"}
