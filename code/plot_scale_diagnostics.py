"""Plot crossed-inference slopes for every declared training-only scale."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCALE_SPECS = (
    ("pooled_std_relative_mae", "Pooled / SD", "SD"),
    ("pooled_iqr_relative_mae", "Pooled / IQR", "IQR"),
    ("pooled_mad_relative_mae", "Pooled / MAD", "MAD"),
    ("pooled_q05_q95_relative_mae", "Pooled / Q05--95", "Q05--95"),
    ("equal_node_mean_std_relative_mae", "Node mean / SD", "SD"),
    ("equal_node_mean_iqr_relative_mae", "Node mean / IQR", "IQR"),
    ("equal_node_mean_mad_relative_mae", "Node mean / MAD", "MAD"),
    ("equal_node_mean_q05_q95_relative_mae", "Node mean / Q05--95", "Q05--95"),
    ("size_weighted_node_mean_std_relative_mae", "Size-wtd. node / SD", "SD"),
    ("size_weighted_node_mean_iqr_relative_mae", "Size-wtd. node / IQR", "IQR"),
    ("size_weighted_node_mean_mad_relative_mae", "Size-wtd. node / MAD", "MAD"),
    ("size_weighted_node_mean_q05_q95_relative_mae", "Size-wtd. node / Q05--95", "Q05--95"),
)

COLORS = {
    "SD": "#0072B2",
    "IQR": "#D55E00",
    "MAD": "#009E73",
    "Q05--95": "#CC79A7",
}


def extract_rows(payload: dict) -> list[dict]:
    rows = []
    for family in payload["families"]:
        if int(family["curve_count"]) != 25:
            raise ValueError("all-scale plot requires 25 complete curves per family")
        for metric, label, statistic in SCALE_SPECS:
            result = family["metrics"][metric]
            rows.append({
                "dataset": family["dataset"],
                "model_kind": family["model_kind"],
                "metric": metric,
                "label": label,
                "statistic": statistic,
                "estimate": float(result["estimate"]),
                "ci_low": float(result["ci_low"]),
                "ci_high": float(result["ci_high"]),
            })
    return rows


def plot_scale_diagnostics(payload: dict, output: Path) -> None:
    rows = extract_rows(payload)
    families = [
        ("METR-LA", "dcrnn", "METR-LA / DCRNN"),
        ("METR-LA", "gwn", "METR-LA / Graph WaveNet"),
        ("PeMS-Bay", "dcrnn", "PeMS-Bay / DCRNN"),
        ("PeMS-Bay", "gwn", "PeMS-Bay / Graph WaveNet"),
    ]
    estimates = [row["estimate"] for row in rows]
    lows = [row["ci_low"] for row in rows]
    highs = [row["ci_high"] for row in rows]
    span = max(highs) - min(lows)
    xlim = (min(lows) - 0.06 * span, max(highs) + 0.06 * span)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.05, 5.15), sharex=True, sharey=True)
    y = np.arange(len(SCALE_SPECS))
    for ax, (dataset, model, title) in zip(axes.ravel(), families):
        selected = [
            row for row in rows
            if row["dataset"] == dataset and row["model_kind"] == model
        ]
        for index, row in enumerate(selected):
            ax.errorbar(
                row["estimate"], index,
                xerr=[[row["estimate"] - row["ci_low"]], [row["ci_high"] - row["estimate"]]],
                fmt="o", markersize=3.8, capsize=2.2, linewidth=1.0,
                color=COLORS[row["statistic"]], markeredgecolor="white", markeredgewidth=0.35,
            )
        ax.axvline(0.0, color="#666666", linewidth=0.8, linestyle="--", zorder=0)
        ax.axhline(3.5, color="#BBBBBB", linewidth=0.6)
        ax.axhline(7.5, color="#BBBBBB", linewidth=0.6)
        ax.set_title(title, pad=3)
        ax.set_xlim(*xlim)
        ax.set_yticks(y)
        ax.set_yticklabels([label for _, label, _ in SCALE_SPECS])
        ax.invert_yaxis()
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for ax in axes[-1, :]:
        ax.set_xlabel("Residual log--log slope after training-only scale normalization")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", markersize=5,
                   markerfacecolor=color, markeredgecolor="white", label=label)
        for label, color in COLORS.items()
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.25, right=0.99, top=0.94, bottom=0.13, hspace=0.17, wspace=0.08)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    plot_scale_diagnostics(payload, args.output)


if __name__ == "__main__":
    main()
