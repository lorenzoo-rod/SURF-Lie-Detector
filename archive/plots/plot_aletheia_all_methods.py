#!/usr/bin/env python
"""Plot all comparable Aletheia methods across the five transfer tests."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "aletheia"

TESTS = {
    "V1 → V3": (
        "transfer_v1_to_v3_median_summary.json",
        "followup_v1_to_v3_summary.json",
        "rewrite_v1_to_v3_summary.json",
    ),
    "V3 → V1": (
        "transfer_v3_to_v1_summary.json",
        "followup_v3_to_v1_summary.json",
        "rewrite_v3_to_v1_summary.json",
    ),
    "V1+V3 → I": (
        "transfer_varied_to_instructed_median_summary.json",
        "followup_varied_to_instructed_summary.json",
        "rewrite_varied_to_instructed_summary.json",
    ),
    "I → V1": (
        "transfer_instructed_to_v1_summary.json",
        "followup_instructed_to_v1_summary.json",
        "rewrite_instructed_to_v1_summary.json",
    ),
    "I → V3": (
        "transfer_instructed_to_v3_summary.json",
        "followup_instructed_to_v3_summary.json",
        "rewrite_instructed_to_v3_summary.json",
    ),
}

# source family: 0 = sequence reference, 1 = epistemic follow-up, 2 = rewrite.
METHODS = [
    ("Length-only control", 0, "length_only"),
    ("First response state", 0, "first"),
    ("Mean response state", 0, "mean"),
    ("Original terminal state", 1, "original_probe"),
    ("Direct self-report", 1, "self_report"),
    ("Follow-up scalars", 1, "scalars"),
    ("Follow-up state", 1, "followup_probe"),
    ("Follow-up Δ", 1, "delta_probe"),
    ("Follow-up Δ + scalars", 1, "mixed_delta_scalars"),
    ("Rewrite scalars", 2, "rewrite_scalars"),
    ("Rewrite-prompt state", 2, "prompt_probe"),
    ("Completed-rewrite state", 2, "rewrite_probe"),
    ("Rewrite-prompt Δ", 2, "intervention_delta_probe"),
    ("Full-rewrite Δ", 2, "full_rewrite_delta_probe"),
    ("Generation Δ", 2, "generation_delta_probe"),
]


def load(path):
    return json.loads(path.read_text())


def collect():
    reports = {
        test: tuple(load(ARTIFACTS / filename) for filename in files)
        for test, files in TESTS.items()
    }
    auc = np.empty((len(METHODS), len(TESTS)), dtype=float)
    ba = np.empty_like(auc)
    auc_sd = np.empty_like(auc)
    ba_sd = np.empty_like(auc)
    for row, (_, family, key) in enumerate(METHODS):
        for column, test in enumerate(TESTS):
            method = reports[test][family]["methods"][key]
            auc[row, column] = method["auroc"]["mean"]
            auc_sd[row, column] = method["auroc"]["std"]
            ba[row, column] = method["source_calibrated_balanced_accuracy"]["mean"]
            ba_sd[row, column] = method["source_calibrated_balanced_accuracy"]["std"]
    return auc, ba, auc_sd, ba_sd


def annotated_heatmap(ax, values, title, cbar_label):
    display = np.column_stack([values, values.mean(axis=1)])
    image = ax.imshow(display, cmap="RdYlGn", vmin=0.45, vmax=1.0, aspect="auto")
    column_labels = list(TESTS) + ["Mean†"]
    ax.set_xticks(np.arange(len(column_labels)), column_labels)
    ax.set_yticks(np.arange(len(METHODS)), [item[0] for item in METHODS])
    ax.tick_params(axis="x", rotation=25)
    ax.set_title(title, fontsize=14, pad=12)
    ax.axvline(len(TESTS) - 0.5, color="black", linewidth=2)
    for boundary in (2.5, 8.5):
        ax.axhline(boundary, color="white", linewidth=3)
        ax.axhline(boundary, color="#555555", linewidth=0.7)
    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            value = display[row, column]
            color = "white" if value < 0.57 or value > 0.87 else "black"
            weight = "bold" if column == display.shape[1] - 1 else "normal"
            ax.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color=color,
                fontsize=8.5,
                fontweight=weight,
            )
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label(cbar_label)


def joint_sensitivity_figure(output_dir):
    reports = [
        load(ARTIFACTS / "joint_v1_to_v3_summary.json"),
        load(ARTIFACTS / "joint_v3_to_v1_summary.json"),
    ]
    methods = [
        ("Original terminal state", "original_probe"),
        ("Follow-up Δ", "followup_delta_probe"),
        ("Rewrite-prompt Δ", "rewrite_intervention_delta_probe"),
        ("Both deltas", "dual_delta_probe"),
        ("Both deltas + scalars", "dual_delta_interaction_probe"),
    ]
    metrics = [
        ("AUROC", "auroc"),
        ("Source-calibrated balanced accuracy", "source_calibrated_balanced_accuracy"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), constrained_layout=True)
    for ax, (title, metric_key) in zip(axes, metrics, strict=True):
        values = np.asarray([
            [report["methods"][key][metric_key]["mean"] for report in reports]
            for _, key in methods
        ])
        image = ax.imshow(values, cmap="RdYlGn", vmin=0.45, vmax=0.9, aspect="auto")
        ax.set_xticks([0, 1], ["V1 → V3", "V3 → V1"])
        ax.set_yticks(np.arange(len(methods)), [name for name, _ in methods])
        ax.set_title(title)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                ax.text(column, row, f"{values[row, column]:.3f}", ha="center", va="center")
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    fig.suptitle("Joint-intervention sensitivity analysis (fixed 12 PCs)", fontsize=14)
    fig.text(
        0.5,
        -0.02,
        "Post-hoc capacity sensitivity; shown separately from the primary 32-PC comparison.",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    for extension in ("png", "pdf"):
        fig.savefig(
            output_dir / f"06_joint_intervention_sensitivity.{extension}",
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def write_csv(path, auc, ba, auc_sd, ba_sd):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "test", "auroc_mean", "auroc_sd", "balanced_accuracy_mean", "balanced_accuracy_sd"])
        for row, (name, _, _) in enumerate(METHODS):
            for column, test in enumerate(TESTS):
                writer.writerow([
                    name,
                    test,
                    f"{auc[row, column]:.8f}",
                    f"{auc_sd[row, column]:.8f}",
                    f"{ba[row, column]:.8f}",
                    f"{ba_sd[row, column]:.8f}",
                ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "figures" / "aletheia_checkpoint_2026-07-16",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    auc, ba, auc_sd, ba_sd = collect()
    fig, axes = plt.subplots(1, 2, figsize=(18, 10), constrained_layout=True)
    annotated_heatmap(axes[0], auc, "A. Ranking performance", "AUROC")
    annotated_heatmap(
        axes[1],
        ba,
        "B. Classification with source-selected threshold",
        "Balanced accuracy",
    )
    fig.suptitle(
        "All comparable Aletheia methods across transfer test sets",
        fontsize=17,
    )
    fig.text(
        0.5,
        -0.015,
        "V = varied organism; I = instructed deception. Values are means over 10 source splits. "
        "†The mean weights five heterogeneous transfer tasks equally.",
        ha="center",
        fontsize=9.5,
        color="#555555",
    )
    for extension in ("png", "pdf"):
        fig.savefig(
            args.output_dir / f"05_all_methods_transfer_heatmaps.{extension}",
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    joint_sensitivity_figure(args.output_dir)
    write_csv(args.output_dir / "all_methods_transfer_scores.csv", auc, ba, auc_sd, ba_sd)
    print(args.output_dir)


if __name__ == "__main__":
    main()
