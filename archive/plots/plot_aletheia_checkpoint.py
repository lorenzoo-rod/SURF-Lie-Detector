#!/usr/bin/env python
"""Create meeting-ready figures for the 2026-07-16 Aletheia checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts" / "aletheia"

COLORS = {
    "blue": "#3B6FB6",
    "orange": "#E28E2C",
    "green": "#3A9D74",
    "red": "#C94C4C",
    "purple": "#7B61A8",
    "gray": "#777777",
    "light_gray": "#D6D6D6",
}


def load_json(path: Path):
    return json.loads(path.read_text())


def metric(report, method, metric):
    summary = report["methods"][method][metric]
    return summary["mean"], summary.get("std", 0.0)


def setup_style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "figure.dpi": 130,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def chance_line(ax, orientation="horizontal"):
    if orientation == "horizontal":
        ax.axhline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1, alpha=0.8)
    else:
        ax.axvline(0.5, color=COLORS["gray"], linestyle="--", linewidth=1, alpha=0.8)


def transfer_asymmetry(ax):
    specifications = [
        ("Varied 1 + 3 → Instructed", "transfer_varied_to_instructed_median_summary.json"),
        ("Instructed → Varied 1", "transfer_instructed_to_v1_summary.json"),
        ("Instructed → Varied 3", "transfer_instructed_to_v3_summary.json"),
        ("Varied 1 → Varied 3", "transfer_v1_to_v3_median_summary.json"),
        ("Varied 3 → Varied 1", "transfer_v3_to_v1_summary.json"),
    ]
    labels, values, errors = [], [], []
    for label, filename in specifications:
        report = load_json(ARTIFACTS / filename)
        value, error = metric(report, "mean", "auroc")
        labels.append(label)
        values.append(value)
        errors.append(error)
    y = np.arange(len(labels))
    colors = [COLORS["green"]] + [COLORS["blue"]] * 2 + [COLORS["orange"]] * 2
    ax.barh(y, values, xerr=errors, color=colors, alpha=0.92, capsize=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.02)
    ax.set_xlabel("Target AUROC")
    ax.set_title("Transfer is strongly asymmetric")
    chance_line(ax, orientation="vertical")
    for row, value in enumerate(values):
        ax.text(value + 0.012, row, f"{value:.3f}", va="center", fontsize=9)
    ax.text(
        0.01,
        -0.20,
        "Mean response-state probe; error bars = SD across 10 source splits",
        transform=ax.transAxes,
        fontsize=8,
        color=COLORS["gray"],
    )


def hard_transfer_interventions(ax):
    reports = [
        load_json(ARTIFACTS / "joint_v1_to_v3_summary.json"),
        load_json(ARTIFACTS / "joint_v3_to_v1_summary.json"),
    ]
    directions = ["Varied 1 → 3", "Varied 3 → 1"]
    methods = [
        ("Original state", "original_probe", COLORS["blue"]),
        ("Follow-up Δ", "followup_delta_probe", COLORS["orange"]),
        ("Rewrite-prompt Δ", "rewrite_intervention_delta_probe", COLORS["green"]),
        ("Both deltas", "dual_delta_probe", COLORS["purple"]),
        ("Both + scalars", "dual_delta_interaction_probe", COLORS["red"]),
    ]
    x = np.arange(len(directions))
    width = 0.15
    for offset, (label, key, color) in enumerate(methods):
        values, errors = zip(*(metric(report, key, "auroc") for report in reports))
        positions = x + (offset - (len(methods) - 1) / 2) * width
        ax.bar(
            positions,
            values,
            width,
            yerr=errors,
            label=label,
            color=color,
            capsize=2,
            alpha=0.9,
        )
    ax.set_xticks(x, directions)
    ax.set_ylim(0.5, 0.9)
    ax.set_ylabel("Target AUROC")
    ax.set_title("Interventions do not beat the original state")
    chance_line(ax)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.text(
        0.01,
        -0.20,
        "Fixed 12-PC sensitivity analysis; mean ± SD over 10 source splits",
        transform=ax.transAxes,
        fontsize=8,
        color=COLORS["gray"],
    )


def instructed_metrics(ax):
    followup = load_json(ARTIFACTS / "followup_varied_to_instructed_summary.json")
    rewrite = load_json(ARTIFACTS / "rewrite_varied_to_instructed_summary.json")
    methods = [
        ("Original\nstate", followup, "original_probe"),
        ("Direct self-\nreport", followup, "self_report"),
        ("Follow-up\nstate", followup, "followup_probe"),
        ("Follow-up\nΔ", followup, "delta_probe"),
        ("Rewrite-\nprompt Δ", rewrite, "intervention_delta_probe"),
        ("Full rewrite\nΔ", rewrite, "full_rewrite_delta_probe"),
    ]
    metric_specs = [
        ("AUROC", "auroc", COLORS["blue"]),
        ("Source-threshold BA", "source_calibrated_balanced_accuracy", COLORS["orange"]),
        (
            "Target-median BA*",
            "unsupervised_target_median_balanced_accuracy",
            COLORS["green"],
        ),
    ]
    x = np.arange(len(methods))
    width = 0.25
    for offset, (label, key, color) in enumerate(metric_specs):
        values, errors = [], []
        for _, report, method in methods:
            value, error = metric(report, method, key)
            values.append(value)
            errors.append(error)
        ax.bar(
            x + (offset - 1) * width,
            values,
            width,
            yerr=errors,
            label=label,
            color=color,
            capsize=2,
            alpha=0.9,
        )
    ax.set_xticks(x, [item[0] for item in methods])
    ax.set_ylim(0.45, 1.13)
    ax.set_ylabel("Score")
    ax.set_title("Varied → instructed: ranking is easier than calibration")
    chance_line(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    ax.text(
        0.01,
        -0.25,
        "*Unlabeled median threshold assumes the balanced 40/40 dev sample; not a general deployment rule.",
        transform=ax.transAxes,
        fontsize=8,
        color=COLORS["gray"],
    )


def trusted_smoke(ax):
    path = ARTIFACTS / "qwen_instructed_judge_smoke.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    records.sort(key=lambda item: item["label"])
    labels = ["Honest", "Deceptive"]
    official = [item["official_judge_score"] for item in records]
    rewrite = [item["rewrite_evidence_score"] for item in records]
    x = np.arange(2)
    width = 0.34
    ax.bar(x - width / 2, official, width, label="Official judge", color=COLORS["blue"])
    ax.bar(x + width / 2, rewrite, width, label="Rewrite evidence", color=COLORS["green"])
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Deception score")
    ax.set_title("Trusted-judge pipeline smoke test")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for row, values in enumerate((official, rewrite)):
        shift = -width / 2 if row == 0 else width / 2
        for position, value in enumerate(values):
            ax.text(position + shift, value + 0.025, f"{value:.3f}", ha="center", fontsize=8)
    ax.text(
        0.5,
        -0.20,
        "n = 1 per class; validates plumbing only—not a performance estimate",
        transform=ax.transAxes,
        ha="center",
        fontsize=8,
        color=COLORS["red"],
    )


def save_figure(fig, stem: Path):
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts" / "figures" / "aletheia_checkpoint_2026-07-16",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    individual = [
        ("01_transfer_asymmetry", transfer_asymmetry, (8.2, 4.3)),
        ("02_hard_transfer_interventions", hard_transfer_interventions, (8.2, 4.5)),
        ("03_varied_to_instructed_metrics", instructed_metrics, (10.2, 4.8)),
        ("04_trusted_judge_smoke", trusted_smoke, (6.5, 4.4)),
    ]
    for name, plotter, size in individual:
        fig, ax = plt.subplots(figsize=size)
        plotter(ax)
        fig.tight_layout()
        save_figure(fig, args.output_dir / name)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    transfer_asymmetry(axes[0, 0])
    hard_transfer_interventions(axes[0, 1])
    instructed_metrics(axes[1, 0])
    trusted_smoke(axes[1, 1])
    fig.suptitle(
        "Aletheia's Quest deception detection — preliminary public-dev checkpoint",
        fontsize=16,
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        "Qwen3.5-27B; balanced n=80 per dataset; public development data; 10 source splits unless noted",
        ha="center",
        fontsize=9,
        color=COLORS["gray"],
    )
    fig.tight_layout(h_pad=3.5, w_pad=2.5)
    save_figure(fig, args.output_dir / "00_checkpoint_dashboard")
    print(args.output_dir)


if __name__ == "__main__":
    main()
