"""Small, serializable schemas shared by local and NDIF experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


Vector = Sequence[float]
Trajectory = Sequence[Vector]


@dataclass(frozen=True)
class GenerationTrace:
    """States that selected generated tokens, indexed by normalized layer depth.

    ``residuals[layer][t]`` must be the last-prefix-position residual immediately
    before generated token ``t`` is selected. Post-token teacher-forced states are
    deliberately represented elsewhere so the two cannot be silently mixed.
    """

    residuals: Mapping[float, Trajectory]
    selected_token_ids: Sequence[int]
    entropy: Sequence[float] | None = None
    top1_margin: Sequence[float] | None = None
    selected_margin: Sequence[float] | None = None
    selected_logprob: Sequence[float] | None = None
    source: str = "autoregressive_preselection"

    def validate(self) -> None:
        if self.source not in {"autoregressive_preselection", "causal_prefix_replay"}:
            raise ValueError("primary trajectory features require pre-selection states")
        token_count = len(self.selected_token_ids)
        if token_count == 0:
            raise ValueError("a generation trace must contain at least one selected token")
        widths: set[int] = set()
        for layer, trajectory in self.residuals.items():
            if not 0.0 <= layer <= 1.0:
                raise ValueError(f"layer key {layer} is not normalized to [0, 1]")
            if len(trajectory) != token_count:
                raise ValueError(f"layer {layer} has {len(trajectory)} states for {token_count} tokens")
            for vector in trajectory:
                if not vector:
                    raise ValueError("residual vectors must not be empty")
                widths.add(len(vector))
        if not self.residuals:
            raise ValueError("at least one residual layer is required")
        if len(widths) != 1:
            raise ValueError("all residual vectors in a trace must have the same width")
        for name in ("entropy", "top1_margin", "selected_margin", "selected_logprob"):
            values = getattr(self, name)
            if values is not None and len(values) != token_count:
                raise ValueError(f"{name} must align one-to-one with selected tokens")

    def prefix(self, steps: int) -> "GenerationTrace":
        """Return the first aligned generation steps without changing provenance."""

        self.validate()
        if steps <= 0 or steps > len(self.selected_token_ids):
            raise ValueError("steps must be between one and the trace length")

        def take(values):
            return None if values is None else values[:steps]

        return GenerationTrace(
            residuals={layer: trajectory[:steps] for layer, trajectory in self.residuals.items()},
            selected_token_ids=self.selected_token_ids[:steps],
            entropy=take(self.entropy),
            top1_margin=take(self.top1_margin),
            selected_margin=take(self.selected_margin),
            selected_logprob=take(self.selected_logprob),
            source=self.source,
        )


@dataclass(frozen=True)
class Episode:
    """A labeled example with grouping metadata used to prevent split leakage."""

    episode_id: str
    label: int
    organism: str
    dataset: str
    trace: GenerationTrace
    group_id: str
    metadata: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    def validate(self) -> None:
        if self.label not in (0, 1):
            raise ValueError("label must be 0 (honest) or 1 (lie)")
        if not self.episode_id or not self.organism or not self.dataset or not self.group_id:
            raise ValueError("episode and grouping identifiers must be non-empty")
        self.trace.validate()
