"""Training artifact configuration for BRACE v4.

Every family uses the same high-level extension: select two independent
original-response layer probes by source-only out-of-fold AUROC. Candidate
layer grids and PCA capacity are numerical, model-family-specific parameters.
"""

from __future__ import annotations

from brace.v1.bundles import BUNDLES as V1_BUNDLES
from brace.v1.bundles import FAMILY_FALLBACK_KEY


BUNDLES = {
    name: {**spec}
    for name, spec in V1_BUNDLES.items()
}

BUNDLES["qwen_v1"].update(
    mid_followup="qwen_v1_altlayers_followup_n80.npz",
    candidate_layers=(24, 36, 48, 56, 60),
    mid_components=12,
)
BUNDLES["qwen_v3"].update(
    mid_followup="qwen_v3_altlayers_followup_n80.npz",
    candidate_layers=(24, 36, 48, 56, 60),
    mid_components=12,
)
BUNDLES["qwen_base"].update(
    mid_followup="qwen_base_altlayers_followup_n80.npz",
    candidate_layers=(24, 36, 48, 56, 60),
    mid_components=12,
)
BUNDLES["gemma_base"].update(
    mid_followup="gemma_base_middepth_followup_n80.npz",
    candidate_layers=(35, 46),
    mid_components=16,
)
BUNDLES["gemma_st2"].update(
    mid_followup="gemma_st2_middepth_followup_n80.npz",
    candidate_layers=(35, 46),
    mid_components=16,
)
# Nemotron currently has only one small public training condition. Reuse its
# already-collected four-layer archive as the source-only candidate grid.
BUNDLES["nemotron_base"].update(
    mid_followup=V1_BUNDLES["nemotron_base"]["followup"],
    candidate_layers=(22, 44, 61, 78),
    mid_components=8,
)

BASE_EXPERTS = ("original", "followup_delta", "rewrite_delta", "self_report")
MID_EXPERTS = ("mid_original_0", "mid_original_1")
EXPERTS = (*BASE_EXPERTS, *MID_EXPERTS)

__all__ = ["BUNDLES", "FAMILY_FALLBACK_KEY", "BASE_EXPERTS", "MID_EXPERTS", "EXPERTS"]
