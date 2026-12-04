"""Plot every hierarchy-by-seed slope used by the primary crossed inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("raw_mae_equal", "Equal-cell\nraw MAE"),
    ("raw_mae_size_weighted", "Size-weighted\nraw MAE"),
    ("model_minus_persistence_slope", "Model minus\npersistence"),
)
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#666666")


def validate_payload(payload: dict) -> None:
    families = payload.get("families")
    if not isinstance(families, list) or len(families) != 4:
        raise ValueError("expected four dataset-backbone families")
    for family in families:
        partitions = family.get("partition_ids", [])
        seeds = family.get("training_seeds", [])
        expected = len(partitions) * len(seeds)
        if len(partitions) != 5 or len(seeds) != 5 or expected != 25:
            raise ValueError("replicate-slope plot requires the complete 5x5 design")
        for metric, _ in METRICS:
            values = np.asarray(family["metrics"][metric]["curve_slopes"], dtype=float)
            if values.shape != (expected,) or not np.isfinite(values).all():
                raise ValueError(f"{metric} lacks 25 finite complete-curve slopes")


def plot_replicate_slopes(payload: dict, output: str | Path) -> None:
    validate_payload(payload)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.15), sharey=True)
    for ax, family in zip(axes.ravel(), payload["families"]):
        n_seeds = len(family["training_seeds"])
        for metric_index, (metric, label) in enumerate(METRICS):
            summary = family["metrics"][metric]
            slopes = np.asarray(summary["curve_slopes"], dtype=float).reshape(5, n_seeds)
            for hierarchy_index in range(5):
                offsets = np.linspace(-0.13, 0.13, n_seeds)
                x = metric_index + offsets
                ax.scatter(
                    x, slopes[hierarchy_index], s=19, alpha=0.82,
                    color=COLORS[hierarchy_index], edgecolor="white", linewidth=0.35,
                    zorder=3,
                )
            ax.errorbar(
                metric_index, summary["estimate"],
                yerr=[[summary["estimate"] - summary["ci_low"]],
                      [summary["ci_high"] - summary["estimate"]]],
                fmt="D", color="black", markersize=4.2, capsize=3,
                linewidth=1.35, zorder=5,
            )
        ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
        ax.axvline(1.5, color="#BBBBBB", linestyle=":", linewidth=0.8, zorder=1)
        model = "DCRNN" if family["model_kind"] == "dcrnn" else "Fixed-adj. GWN"
        ax.set_title(f'{family["dataset"]} - {model}', fontsize=9.3)
        ax.set_xticks(range(len(METRICS)), [label for _, label in METRICS], fontsize=7.6)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, alpha=0.75)
        ax.tick_params(axis="y", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Descriptive log-log slope", fontsize=8.5)
    axes[1, 0].set_ylabel("Descriptive log-log slope", fontsize=8.5)
    fig.text(
        0.5, 0.012,
        "Each colored point is one complete hierarchy-seed curve; black diamonds show crossed-factor means and 95% intervals.",
        ha="center", fontsize=7.4,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=1.0, w_pad=1.0)
    fig.savefig(output, bbox_inches="tight")
    if output.suffix.lower() != ".png":
        fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    plot_replicate_slopes(payload, args.output)


if __name__ == "__main__":
    main()
