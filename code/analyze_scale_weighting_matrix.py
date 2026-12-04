"""Crossed inference for all robust-scale and evaluation-weight diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crossed_inference import crossed_paired_slope_difference, crossed_slope_inference
from experiment_manifest import HIERARCHIES, SUPPORTS, TRAINING_SEEDS
from result_collection import filter_records, hierarchical_metric_cube, load_result_records
from support_scale_audit import SCALE_NAMES, load_scale_audit


BASE_METRICS = (
    "raw_mae_equal",
    "raw_mae_size_weighted",
    "persistence_mae_equal",
    "historical_mean_mae_equal",
    "seasonal_naive_mae_equal",
    "persistence_relative_mae",
)
POOLED_METRICS = tuple(f"pooled_{name}_relative_mae" for name in SCALE_NAMES)
EQUAL_NODE_METRICS = tuple(f"equal_node_mean_{name}_relative_mae" for name in SCALE_NAMES)
WEIGHTED_NODE_METRICS = tuple(f"size_weighted_node_mean_{name}_relative_mae" for name in SCALE_NAMES)
METRICS = BASE_METRICS + POOLED_METRICS + EQUAL_NODE_METRICS + WEIGHTED_NODE_METRICS

PLOT_LABELS = {
    "raw_mae_equal": "Raw equal-cell MAE",
    "raw_mae_size_weighted": "Raw size-weighted MAE",
    "persistence_relative_mae": "Persistence ratio",
    "pooled_std_relative_mae": "Pooled SD",
    "pooled_iqr_relative_mae": "Pooled IQR",
    "pooled_mad_relative_mae": "Pooled MAD",
    "pooled_q05_q95_relative_mae": "Pooled 5--95%",
    "equal_node_mean_std_relative_mae": "Mean node SD",
    "equal_node_mean_iqr_relative_mae": "Mean node IQR",
    "equal_node_mean_mad_relative_mae": "Mean node MAD",
    "equal_node_mean_q05_q95_relative_mae": "Mean node 5--95%",
    "weighting_slope_difference": "Size-weighted - equal-cell",
}


def augment_records_with_scale_audit(records: list[dict], scale_audit: dict) -> list[dict]:
    """Derive support-normalized errors from observed training targets only."""
    lookup = {
        (row["dataset"], row["partition_id"], int(row["support_count"])): row
        for row in scale_audit["records"]
    }
    if len(lookup) != len(scale_audit["records"]):
        raise ValueError("duplicate support-scale audit rows")
    augmented = []
    for source in records:
        record = dict(source)
        key = (record["dataset"], record["partition_id"], int(record["support_count"]))
        if key not in lookup:
            raise ValueError(f"missing support-scale audit for {key}")
        audit = lookup[key]
        raw_equal = float(record["raw_mae_equal"])
        raw_weighted = float(record["raw_mae_size_weighted"])
        for name in SCALE_NAMES:
            record[f"pooled_{name}_relative_mae"] = raw_equal / float(audit["pooled"][name])
            record[f"equal_node_mean_{name}_relative_mae"] = (
                raw_equal / float(audit["equal_mean_node"][name])
            )
            record[f"size_weighted_node_mean_{name}_relative_mae"] = (
                raw_weighted / float(audit["size_weighted_mean_node"][name])
            )
        augmented.append(record)
    return augmented

def _inference_payload(inference) -> dict:
    slopes = inference.curve_slopes
    return {
        "estimate": float(inference.estimate),
        "ci_low": float(inference.ci_low),
        "ci_high": float(inference.ci_high),
        "curve_slopes": slopes.tolist(),
        "curve_slope_mean": float(slopes.mean()),
        "curve_slope_std": float(slopes.std(ddof=1)),
        "curve_slope_min": float(slopes.min()),
        "curve_slope_max": float(slopes.max()),
        "curve_slope_median": float(np.median(slopes)),
        "curve_slope_q25": float(np.quantile(slopes, 0.25)),
        "curve_slope_q75": float(np.quantile(slopes, 0.75)),
        "leave_one_hierarchy_out": inference.leave_one_hierarchy_out.tolist(),
        "leave_one_seed_out": inference.leave_one_seed_out.tolist(),
        "leave_one_support_out": inference.leave_one_support_out.tolist(),
    }


def analyze_family(
    records: list[dict], dataset: str, model: str, *,
    n_bootstrap: int = 5_000, random_seed: int = 0,
) -> dict:
    partitions = [f"nested_agglomerative_j{jitter:.3f}_h{seed}" for seed, jitter in HIERARCHIES]
    supports = list(SUPPORTS[dataset])
    seeds = list(TRAINING_SEEDS)
    selected = filter_records(
        records, dataset=dataset, model_kind=model, graph_variant="observed", aggregation="mean",
    )
    cubes = {
        metric: hierarchical_metric_cube(selected, metric, supports, partitions, seeds)
        for metric in METRICS
    }
    metrics = {}
    for index, (metric, cube) in enumerate(cubes.items()):
        metrics[metric] = _inference_payload(crossed_slope_inference(
            np.asarray(supports), cube, n_bootstrap=n_bootstrap, random_seed=random_seed + index,
        ))
    metrics["weighting_slope_difference"] = _inference_payload(crossed_paired_slope_difference(
        np.asarray(supports), cubes["raw_mae_size_weighted"], cubes["raw_mae_equal"],
        n_bootstrap=n_bootstrap, random_seed=random_seed + len(cubes),
    ))
    metrics["model_minus_persistence_slope"] = _inference_payload(crossed_paired_slope_difference(
        np.asarray(supports), cubes["raw_mae_equal"], cubes["persistence_mae_equal"],
        n_bootstrap=n_bootstrap, random_seed=random_seed + len(cubes) + 1,
    ))
    return {
        "dataset": dataset,
        "model_kind": model,
        "support_counts": supports,
        "partition_ids": partitions,
        "training_seeds": seeds,
        "curve_count": len(partitions) * len(seeds),
        "n_bootstrap": n_bootstrap,
        "random_seed": random_seed,
        "bootstrap_unit": "hierarchy and training seed resampled as crossed factors",
        "metrics": metrics,
    }


def analyze_matrix(
    records: list[dict], *, scale_audit: dict, n_bootstrap: int = 5_000, random_seed: int = 0,
) -> dict:
    records = augment_records_with_scale_audit(records, scale_audit)
    families = []
    for dataset in SUPPORTS:
        for model in ("dcrnn", "gwn"):
            families.append(analyze_family(
                records, dataset, model, n_bootstrap=n_bootstrap,
                random_seed=random_seed + 100 * len(families),
            ))
    return {
        "analysis_type": "robust_scale_and_weighting_crossed_inference",
        "n_bootstrap": n_bootstrap,
        "random_seed": random_seed,
        "scale_source": "observed targets in chronological training split only; imputed inputs excluded",
        "node_scale_estimand": "raw MAE divided by the arithmetic mean of per-support-node scales",
        "population_weighted_node_scale_estimand": (
            "cluster-size-weighted raw MAE divided by the cluster-size-weighted mean of node scales"
        ),
        "families": families,
    }


def plot_matrix(payload: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), sharex=True, sharey=True)
    metric_names = list(PLOT_LABELS)
    y = np.arange(len(metric_names))
    for panel, (axis, family) in enumerate(zip(axes.flat, payload["families"])):
        values = np.array([family["metrics"][name]["estimate"] for name in metric_names])
        low = np.array([family["metrics"][name]["ci_low"] for name in metric_names])
        high = np.array([family["metrics"][name]["ci_high"] for name in metric_names])
        axis.errorbar(
            values, y, xerr=np.vstack((values - low, high - values)), fmt="o",
            color="#0072B2", ecolor="#4D4D4D", capsize=2, markersize=3.5, linewidth=0.8,
        )
        axis.axvline(0.0, color="#999999", linewidth=0.8, linestyle="--")
        axis.text(
            0.02, 0.96, f"({chr(97 + panel)}) {family['dataset']} / {family['model_kind'].upper()}",
            transform=axis.transAxes, va="top", ha="left", fontweight="bold",
        )
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", color="#E0E0E0", linewidth=0.5)
        axis.set_yticks(y, [PLOT_LABELS[name] for name in metric_names])
    for axis in axes[-1, :]:
        axis.set_xlabel("Log--log slope (95% crossed-bootstrap interval)")
    figure.tight_layout(pad=0.6)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--scale-audit", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    records = [record for directory in args.results_dir for record in load_result_records(directory)]
    payload = analyze_matrix(
        records, scale_audit=load_scale_audit(args.scale_audit),
        n_bootstrap=args.bootstrap, random_seed=args.random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.figure:
        plot_matrix(payload, args.figure)
    print(json.dumps({
        "families": len(payload["families"]),
        "metrics_per_family": len(payload["families"][0]["metrics"]),
        "output": str(args.output),
        "figure": None if args.figure is None else str(args.figure),
    }))


if __name__ == "__main__":
    main()
