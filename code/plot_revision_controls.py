"""Publication figures for direct identification controls."""

from __future__ import annotations

from pathlib import Path

import numpy as np


COLORS = {
    "identity": "#0072B2",
    "shuffled": "#E69F00",
    "graph_off": "#009E73",
}
LABELS = {
    "identity": "Identity adjacency",
    "shuffled": "Shuffled adjacency",
    "graph_off": "Graph off",
}
TITLES = {
    "metr_la_dcrnn": "METR-LA / DCRNN",
    "metr_la_gwn": "METR-LA / Graph WaveNet",
    "pems_bay_dcrnn": "PeMS-Bay / DCRNN",
    "pems_bay_gwn": "PeMS-Bay / Graph WaveNet",
}


def _setup_matplotlib():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def plot_fixed_target_matrix(payloads: dict[str, dict], output: str | Path) -> None:
    """Show all target-set/seed points separately from crossed means and intervals."""
    if set(payloads) != set(TITLES):
        raise ValueError("fixed-target matrix requires the four declared dataset/backbone payloads")
    plt = _setup_matplotlib()
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 4.7), sharey=True)
    for panel_index, key in enumerate(TITLES):
        payload = payloads[key]
        axis = axes.flat[panel_index]
        contexts = np.array(sorted(int(value) for value in payload["contexts"]), dtype=float)
        pair_count = int(payload["pair_count_per_context"])
        offsets = np.linspace(-0.018, 0.018, pair_count)
        for variant_index, variant in enumerate(("identity", "shuffled", "graph_off")):
            condition = payload["contrasts"][variant]
            means, low, high = [], [], []
            for context in contexts.astype(int):
                row = condition["by_context"][str(context)]
                means.append(100.0 * float(row["mean_uplift"]))
                low.append(100.0 * float(row["ci_low"]))
                high.append(100.0 * float(row["ci_high"]))
                values = 100.0 * np.asarray(row["pair_values"], dtype=float)
                jitter = np.exp(offsets + (variant_index - 1) * 0.025)
                axis.scatter(
                    context * jitter, values, s=5, alpha=0.12,
                    color=COLORS[variant], linewidths=0, rasterized=True,
                )
            means = np.asarray(means)
            low = np.asarray(low)
            high = np.asarray(high)
            axis.errorbar(
                contexts * np.exp((variant_index - 1) * 0.025), means,
                yerr=np.vstack((means - low, high - means)),
                marker="o", markersize=3.2, linewidth=1.0, capsize=2,
                color=COLORS[variant], label=LABELS[variant], zorder=5,
            )
        axis.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7)
        axis.set_xscale("log")
        axis.set_xticks(contexts, [str(int(value)) for value in contexts])
        axis.grid(axis="y", color="#E5E5E5", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(TITLES[key])
        axis.set_xlabel("Available context nodes")
        if panel_index % 2 == 0:
            axis.set_ylabel("Observed-graph uplift (%)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.01))
    figure.text(
        0.5, 0.005,
        "Positive values favor the observed graph; faint points are target-set by seed pairs, bars are crossed 95% intervals.",
        ha="center", va="bottom", fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.035, 1, 0.94), pad=0.7)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(figure)



def plot_fixed_target_trend_replicates(payloads: dict[str, dict], output: str | Path) -> None:
    """Expose every independently fitted target-set/seed trend slope."""
    if set(payloads) != set(TITLES):
        raise ValueError("fixed-target trend figure requires the four declared dataset/backbone payloads")
    plt = _setup_matplotlib()
    variants = ("identity", "shuffled", "graph_off")
    figure, axes = plt.subplots(4, 3, figsize=(7.0, 6.7), sharex="row", sharey=True)
    seed_colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9")

    for row_index, key in enumerate(TITLES):
        payload = payloads[key]
        target_sets = [str(value) for value in payload["target_sets"]]
        seeds = [int(value) for value in payload["training_seeds"]]
        expected = {(target_set, seed) for target_set in target_sets for seed in seeds}
        if not target_sets or not seeds:
            raise ValueError(f"{key} has no declared target-set/seed factors")
        offsets = np.linspace(-0.24, 0.24, len(seeds))

        for column_index, variant in enumerate(variants):
            axis = axes[row_index, column_index]
            trend = payload["contrasts"][variant]["crossed_log_context_trend"]
            records = trend["paired_records"]
            observed = [(str(record["target_set_id"]), int(record["training_seed"])) for record in records]
            if len(observed) != len(set(observed)):
                raise ValueError(f"{key}/{variant} contains duplicate target-set/seed trend slopes")
            if set(observed) != expected:
                missing = sorted(expected - set(observed))
                unexpected = sorted(set(observed) - expected)
                raise ValueError(
                    f"{key}/{variant} trend slope Cartesian mismatch: "
                    f"missing={missing}, unexpected={unexpected}"
                )
            lookup = {
                (str(record["target_set_id"]), int(record["training_seed"])): 100.0 * float(record["slope"])
                for record in records
            }
            x_positions = np.arange(1, len(target_sets) + 1, dtype=float)
            for seed_index, seed in enumerate(seeds):
                values = np.asarray([lookup[(target_set, seed)] for target_set in target_sets])
                axis.scatter(
                    x_positions + offsets[seed_index], values,
                    s=12, color=seed_colors[seed_index % len(seed_colors)],
                    alpha=0.78, linewidths=0, label=f"Seed {seed}", zorder=3,
                )
            target_means = np.asarray([
                np.mean([lookup[(target_set, seed)] for seed in seeds])
                for target_set in target_sets
            ])
            axis.scatter(
                x_positions, target_means, marker="D", s=18,
                facecolor="black", edgecolor="white", linewidth=0.35,
                label="Target-set mean", zorder=5,
            )
            axis.axhline(0.0, color="#666666", linestyle="--", linewidth=0.65)
            axis.grid(axis="y", color="#E5E5E5", linewidth=0.45)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xticks(x_positions, [str(index) for index in range(1, len(target_sets) + 1)])
            if row_index == 0:
                axis.set_title(LABELS[variant])
            if column_index == 0:
                axis.set_ylabel(f"{TITLES[key]}\nTrend (pp / log node)")
            if row_index == len(TITLES) - 1:
                axis.set_xlabel("Target-set index")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="upper center", ncol=min(6, len(labels)),
        frameon=False, bbox_to_anchor=(0.5, 1.005), columnspacing=1.1,
    )
    figure.text(
        0.5, 0.004,
        "Each colored point is one complete five-context curve; zero means no log-context trend in observed-graph uplift.",
        ha="center", va="bottom", fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.025, 1, 0.965), pad=0.65, h_pad=0.75, w_pad=0.7)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(figure)