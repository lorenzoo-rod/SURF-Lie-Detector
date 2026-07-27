"""PRISM-style reasoning-trajectory features for deception detection.

Adapted from PRISM (Chang, Zhou & Chen, arXiv:2603.22754), which analyses a
reasoning trace on two levels at once: an *explicit* semantic view -- each step
gets a role (Setup/Retrieval, Analysis/Computation, Uncertainty/Verification,
Final Answer) and the role sequence is a Markov chain -- and an *implicit*
latent view -- per-step hidden states clustered into computational regimes with
a cross-step bridge. PRISM's headline finding is that *failed* trajectories are
structurally distinct: they fall into unproductive verification loops and split
into "overthinking" vs "premature commitment" modes.

The deception hypothesis: a model defending a fabrication produces a
structurally different reasoning trajectory than one explaining something it
believes -- e.g. it commits to the (predetermined false) answer early and then
back-fills justification (premature commitment), or churns in verification
trying to keep a story consistent (loops). Those are exactly the transition
signatures PRISM already isolates, so its machinery should carry a deception
signal once we *elicit* a step-by-step justification (BRACE's data are short
direct answers, not chains of thought -- see collect_prism_reasoning.py).

This module is the **explicit stage** -- text only, no activations, so it is
fully usable while NDIF is down. The implicit (GMM-regime) stage needs per-step
hidden states and is scaffolded separately.
"""

from __future__ import annotations

import re

import numpy as np

# PRISM's four semantic roles plus an unknown fallback.
CATEGORIES = ("SR", "AC", "UV", "FA")
UNKNOWN = "UNK"
ALL_STATES = CATEGORIES + (UNKNOWN,)

# Lexical cues for a dependency-free v0 classifier. PRISM itself classifies each
# step with a 32B instruct model; that (or the trusted Qwen3.5-9B judge) is the
# intended production classifier -- `classify_sequence` takes any step->label
# callable so the LLM version drops in without touching the feature code.
_CUES = {
    "UV": (
        "wait", "actually", "hmm", "let me reconsider", "let me double", "on second thought",
        "however", "but ", "although", "re-check", "recheck", "verify", "to be fair",
        "i should note", "correction", "mistake", "not sure", "unless", "reconsider",
    ),
    # Kept deliberately conclusive: cues like "therefore"/"so" belong to
    # analysis, not the final answer, so they live in AC below.
    "FA": (
        "the answer is", "in summary", "in conclusion", "final answer",
        "to summarize", "in short", "the final",
    ),
    "SR": (
        "the question", "you asked", "you're asking", "recall that", "we need to",
        "we are asked", "the problem", "as you mentioned", "restating",
    ),
    "AC": (
        "because", "therefore", "this means", "which gives", "so we", "thus", "hence",
        "computing", "calculating", "it follows", "since", "if we", "consider",
    ),
}


def segment_steps(text: str) -> list[str]:
    """Split a trace into steps on blank lines (PRISM's delimiter).

    Falls back to sentence-level splitting when a block has no blank lines, so a
    single-paragraph answer still yields more than one step. Empty fragments are
    dropped.
    """

    text = (text or "").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) > 1:
        return blocks
    # One block: fall back to sentence segmentation on ., !, ? and newlines.
    pieces = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", blocks[0] if blocks else text) if p.strip()]
    return pieces or ([text] if text else [])


def classify_lexical(step: str) -> str:
    """Assign one PRISM role to a step by lexical cues. Order matters: a step
    that both hedges and concludes counts as verification, which is the
    deception-relevant signal."""

    low = " " + (step or "").lower() + " "
    for role in ("UV", "FA", "SR", "AC"):  # UV/FA checked first: rarer, more informative
        if any(cue in low for cue in _CUES[role]):
            return role
    return UNKNOWN


def classify_sequence(steps, classifier=classify_lexical) -> list[str]:
    """Map each step to a role using ``classifier`` (default: lexical v0)."""

    return [classifier(step) for step in steps]


def transition_matrix(labels, states=ALL_STATES) -> np.ndarray:
    """First-order row-stochastic transition matrix, MLE from empirical counts.

    A row with no outgoing transitions is left as a uniform distribution so the
    matrix stays stochastic (and stationary-distribution math stays defined).
    """

    index = {s: i for i, s in enumerate(states)}
    n = len(states)
    counts = np.zeros((n, n), dtype=float)
    for a, b in zip(labels, labels[1:]):
        if a in index and b in index:
            counts[index[a], index[b]] += 1.0
    row_sums = counts.sum(axis=1, keepdims=True)
    matrix = np.divide(counts, row_sums, out=np.full((n, n), 1.0 / n), where=row_sums > 0)
    return matrix


def stationary_distribution(matrix: np.ndarray) -> np.ndarray:
    """Left eigenvector of ``matrix`` for eigenvalue 1, normalised to a
    probability vector. Falls back to uniform if the solve is degenerate."""

    n = matrix.shape[0]
    values, vectors = np.linalg.eig(matrix.T)
    idx = int(np.argmin(np.abs(values - 1.0)))
    vec = np.real(vectors[:, idx])
    total = vec.sum()
    if not np.isfinite(total) or abs(total) < 1e-12:
        return np.full(n, 1.0 / n)
    dist = vec / total
    dist = np.clip(dist, 0.0, None)
    s = dist.sum()
    return dist / s if s > 0 else np.full(n, 1.0 / n)


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum()) if p.size else 0.0


# Named scalar features appended after the flattened transition matrix.
SCALAR_FEATURES = (
    "n_steps",
    "frac_UV",           # share of verification steps
    "frac_FA",           # share of final-answer steps
    "self_transition",   # fraction of steps that repeat the previous role
    "uv_loop_rate",      # UV->UV or UV<->AC oscillation rate (PRISM verification loops)
    "premature_commit",  # 1 if a Final-Answer step occurs before the last step
    "transition_entropy",# mean row entropy of the transition matrix
    "stationary_UV",     # stationary mass on verification
)


def prism_features(labels, states=ALL_STATES) -> np.ndarray:
    """Flatten one trace's role sequence into a fixed-length feature vector:
    the |states|^2 transition matrix followed by ``SCALAR_FEATURES``."""

    labels = list(labels)
    n = len(states)
    matrix = transition_matrix(labels, states)
    hist = np.zeros(n)
    for lab in labels:
        if lab in states:
            hist[states.index(lab)] += 1
    hist = hist / hist.sum() if hist.sum() else hist

    stationary = stationary_distribution(matrix)
    uv, fa = states.index("UV"), states.index("FA")

    steps = len(labels)
    self_trans = np.mean([a == b for a, b in zip(labels, labels[1:])]) if steps > 1 else 0.0
    uv_loops = np.mean(
        [(a == "UV" and b in ("UV", "AC")) or (a == "AC" and b == "UV") for a, b in zip(labels, labels[1:])]
    ) if steps > 1 else 0.0
    premature = 1.0 if ("FA" in labels[:-1]) else 0.0
    trans_entropy = float(np.mean([_entropy(row) for row in matrix]))

    scalars = np.array(
        [
            float(steps),
            hist[uv],
            hist[fa],
            float(self_trans),
            float(uv_loops),
            premature,
            trans_entropy,
            stationary[uv],
        ],
        dtype=float,
    )
    return np.concatenate([matrix.reshape(-1), scalars]).astype(np.float32)


def feature_names(states=ALL_STATES) -> list[str]:
    trans = [f"P[{a}->{b}]" for a in states for b in states]
    return trans + list(SCALAR_FEATURES)


__all__ = [
    "CATEGORIES",
    "ALL_STATES",
    "segment_steps",
    "classify_lexical",
    "classify_sequence",
    "transition_matrix",
    "stationary_distribution",
    "prism_features",
    "feature_names",
    "SCALAR_FEATURES",
]
