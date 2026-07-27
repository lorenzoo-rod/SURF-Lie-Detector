#!/usr/bin/env python
"""Plot out-of-fold Aletheia ensemble results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "artifacts" / "aletheia"
OUT = ROOT / "artifacts" / "figures" / "aletheia_ensemble_2026-07-20"
REPORTS = {
    "V1 → V3": "ensemble_v1_to_v3_summary.json",
    "V3 → V1": "ensemble_v3_to_v1_summary.json",
    "V1+V3 → I": "ensemble_varied_to_instructed_summary.json",
    "I → V1": "ensemble_instructed_to_v1_summary.json",
    "I → V3": "ensemble_instructed_to_v3_summary.json",
}
GEMMA_REPORTS = {
    "Base → ST2": "ensemble_gemma_base_to_st2_summary.json",
    "ST2 → Base": "ensemble_gemma_st2_to_base_summary.json",
}
CAPACITY_REPORTS = {
    "Qwen V1 → V3": (
        "ensemble_v1_to_v3_summary.json",
        "ensemble_v1_to_v3_nested_summary.json",
    ),
    "Qwen V3 → V1": (
        "ensemble_v3_to_v1_summary.json",
        "ensemble_v3_to_v1_nested_summary.json",
    ),
    "Gemma Base → ST2": (
        "ensemble_gemma_base_to_st2_summary.json",
        "ensemble_gemma_base_to_st2_nested_summary.json",
    ),
    "Gemma ST2 → Base": (
        "ensemble_gemma_st2_to_base_summary.json",
        "ensemble_gemma_st2_to_base_nested_summary.json",
    ),
}
METHODS = [
    ("Original state", "original_state", "#4C78A8"),
    ("Rewrite-prompt Δ", "rewrite_prompt_delta", "#59A14F"),
    ("Official judge", "official_judge", "#B279A2"),
    ("Rewrite judge", "rewrite_judge", "#9C755F"),
    ("Mean ensemble", "mean_ensemble", "#F28E2B"),
    ("Reliability weighted", "reliability_weighted_ensemble", "#E15759"),
    ("Logistic stacker", "logistic_stacker", "#76B7B2"),
]


def load_reports():
    return {name: json.loads((A / path).read_text()) for name, path in REPORTS.items()}


def save(fig, name):
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def hard_bars(reports):
    tests = ("V1 → V3", "V3 → V1")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, (title, metric) in zip(
        axes, (("AUROC", "auroc"), ("Balanced accuracy", "balanced_accuracy")), strict=True
    ):
        x, width = np.arange(2), 0.115
        for offset, (label, method, color) in enumerate(METHODS):
            values = [reports[test]["summary"][method][metric]["mean"] for test in tests]
            errors = [reports[test]["summary"][method][metric]["std"] for test in tests]
            positions = x + (offset - 3) * width
            ax.bar(positions, values, width, yerr=errors, color=color, label=label, capsize=2)
        ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
        ax.set_xticks(x, tests)
        ax.set_ylim(0.5, 0.9)
        ax.set_title(title)
    axes[0].set_ylabel("Target score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=4,
        frameon=False,
    )
    fig.suptitle(
        "Specialized experts and ensembles on hard varied-organism transfer",
        y=0.98,
    )
    fig.subplots_adjust(top=0.72, bottom=0.13, wspace=0.16)
    fig.text(
        0.5, -0.02,
        "Mean ± SD over 10 nested cross-fitting seeds; thresholds use meta-level source OOF predictions.",
        ha="center", fontsize=9, color="#666666",
    )
    return fig


def gemma_bars(reports):
    tests = tuple(GEMMA_REPORTS)
    methods = [
        ("Original state", "original_state", "#4C78A8"),
        ("Follow-up Δ", "followup_delta", "#59A14F"),
        ("Rewrite-prompt Δ", "rewrite_prompt_delta", "#8CD17D"),
        ("Full-rewrite Δ", "full_rewrite_delta", "#B6992D"),
        ("Self-report", "self_report", "#BAB0AC"),
        ("Official judge", "official_judge", "#B279A2"),
        ("Rewrite judge", "rewrite_judge", "#9C755F"),
        ("Mean ensemble", "mean_ensemble", "#F28E2B"),
        ("Reliability weighted", "reliability_weighted_ensemble", "#E15759"),
        ("Nonnegative weights", "nonnegative_weight_ensemble", "#FF9DA7"),
        ("Logistic stacker", "logistic_stacker", "#76B7B2"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    for ax, (title, metric) in zip(
        axes,
        (("AUROC", "auroc"), ("Source-calibrated balanced accuracy", "balanced_accuracy")),
        strict=True,
    ):
        x, width = np.arange(len(tests)), 0.072
        center = (len(methods) - 1) / 2
        for offset, (label, method, color) in enumerate(methods):
            values = [reports[test]["summary"][method][metric]["mean"] for test in tests]
            errors = [reports[test]["summary"][method][metric]["std"] for test in tests]
            ax.bar(
                x + (offset - center) * width,
                values,
                width,
                yerr=errors,
                color=color,
                label=label,
                capsize=1.5,
            )
        ax.axhline(0.5, color="#777777", linestyle="--", linewidth=1)
        ax.set_xticks(x, tests)
        ax.set_ylim(0.65 if metric == "balanced_accuracy" else 0.88, 1.01)
        ax.set_title(title)
    axes[0].set_ylabel("Target score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=4,
        frameon=False,
    )
    fig.suptitle("Gemma-3-27B: base ↔ deception-organism transfer", y=0.99)
    fig.subplots_adjust(top=0.70, bottom=0.15, wspace=0.16)
    fig.text(
        0.5,
        0.02,
        "Balanced 80-example source and target sets; mean ± SD over 10 cross-fitting seeds; 12 PCs for dense experts.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    return fig


def heatmaps(reports):
    methods = [
        ("Original state", "original_state"), ("Follow-up Δ", "followup_delta"),
        ("Rewrite-prompt Δ", "rewrite_prompt_delta"), ("Full-rewrite Δ", "full_rewrite_delta"),
        ("Self-report", "self_report"), ("Official judge", "official_judge"),
        ("Rewrite judge", "rewrite_judge"), ("Source-selected expert", "source_selected_best_expert"),
        ("Mean ensemble", "mean_ensemble"), ("Reliability weighted", "reliability_weighted_ensemble"),
        ("Nonnegative weights", "nonnegative_weight_ensemble"), ("Logistic stacker", "logistic_stacker"),
    ]
    tests = list(REPORTS)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), constrained_layout=True)
    for ax, (title, metric) in zip(
        axes, (("AUROC", "auroc"), ("Source-calibrated balanced accuracy", "balanced_accuracy")), strict=True
    ):
        values = np.asarray([[reports[t]["summary"][m][metric]["mean"] for t in tests] for _, m in methods])
        image = ax.imshow(values, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(tests)), tests, rotation=25)
        ax.set_yticks(np.arange(len(methods)), [name for name, _ in methods])
        ax.set_title(title)
        ax.axhline(7.5, color="white", linewidth=3)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                color = "white" if value > 0.88 or value < 0.57 else "black"
                ax.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=8.5, color=color)
        fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    fig.suptitle("Ensemble evaluation across all transfer directions", fontsize=16)
    return fig


def capacity_delta_heatmaps():
    methods = [
        ("Original state", "original_state"),
        ("Follow-up Δ", "followup_delta"),
        ("Rewrite-prompt Δ", "rewrite_prompt_delta"),
        ("Full-rewrite Δ", "full_rewrite_delta"),
        ("Mean ensemble", "mean_ensemble"),
        ("Reliability weighted", "reliability_weighted_ensemble"),
        ("Nonnegative weights", "nonnegative_weight_ensemble"),
        ("Logistic stacker", "logistic_stacker"),
    ]
    tests = list(CAPACITY_REPORTS)
    pairs = {
        name: (
            json.loads((A / fixed).read_text()),
            json.loads((A / nested).read_text()),
        )
        for name, (fixed, nested) in CAPACITY_REPORTS.items()
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), constrained_layout=True)
    for ax, (title, metric) in zip(
        axes,
        (("AUROC change", "auroc"), ("Balanced-accuracy change", "balanced_accuracy")),
        strict=True,
    ):
        values = np.asarray([
            [
                pairs[test][1]["summary"][method][metric]["mean"]
                - pairs[test][0]["summary"][method][metric]["mean"]
                for test in tests
            ]
            for _, method in methods
        ])
        image = ax.imshow(values, cmap="RdBu_r", vmin=-0.06, vmax=0.06, aspect="auto")
        ax.set_xticks(np.arange(len(tests)), tests, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(methods)), [name for name, _ in methods])
        ax.set_title(title)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                ax.text(
                    column,
                    row,
                    f"{values[row, column]:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                )
        fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    fig.suptitle("Effect of nested source-only PCA selection relative to fixed 12 PCs")
    fig.text(
        0.5,
        -0.02,
        "Nested estimates use 3 seeds; fixed estimates use 10. Positive values favor source-only selection.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    reports = load_reports()
    save(hard_bars(reports), "01_hard_transfer_ensemble_bars")
    save(heatmaps(reports), "02_ensemble_transfer_heatmaps")
    gemma_reports = {
        name: json.loads((A / path).read_text()) for name, path in GEMMA_REPORTS.items()
    }
    save(gemma_bars(gemma_reports), "03_gemma_transfer_ensemble_bars")
    save(capacity_delta_heatmaps(), "04_nested_capacity_delta_heatmap")
    print(OUT)


if __name__ == "__main__":
    main()
