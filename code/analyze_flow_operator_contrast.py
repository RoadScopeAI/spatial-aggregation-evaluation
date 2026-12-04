"""Matched crossed inference for detector-total sum versus mean-flow operators."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from crossed_inference import crossed_paired_slope_difference, crossed_slope_inference
from result_collection import hierarchical_metric_cube, load_result_records


def analyze(
    sum_records, mean_records, *, metric, supports, partitions, seeds,
    n_bootstrap=5000, random_seed=11,
):
    sum_cube = hierarchical_metric_cube(sum_records, metric, supports, partitions, seeds)
    mean_cube = hierarchical_metric_cube(mean_records, metric, supports, partitions, seeds)
    sum_result = crossed_slope_inference(
        np.asarray(supports), sum_cube, n_bootstrap=n_bootstrap, random_seed=random_seed,
    )
    mean_result = crossed_slope_inference(
        np.asarray(supports), mean_cube, n_bootstrap=n_bootstrap, random_seed=random_seed + 1,
    )
    paired_result = crossed_paired_slope_difference(
        np.asarray(supports), sum_cube, mean_cube,
        n_bootstrap=n_bootstrap, random_seed=random_seed + 2,
    )

    def summarize(result):
        curve_records = [
            {
                "partition_id": partition,
                "training_seed": int(seed),
                "slope": float(result.curve_slopes[partition_index * len(seeds) + seed_index]),
            }
            for partition_index, partition in enumerate(partitions)
            for seed_index, seed in enumerate(seeds)
        ]
        return {
            "estimate": result.estimate,
            "ci_low": result.ci_low,
            "ci_high": result.ci_high,
            "curve_slopes": result.curve_slopes.tolist(),
            "curve_records": curve_records,
            "curve_slope_mean": float(result.curve_slopes.mean()),
            "curve_slope_std": float(result.curve_slopes.std(ddof=1)),
            "curve_slope_minimum": float(result.curve_slopes.min()),
            "curve_slope_maximum": float(result.curve_slopes.max()),
            "leave_one_hierarchy_out": result.leave_one_hierarchy_out.tolist(),
            "leave_one_seed_out": result.leave_one_seed_out.tolist(),
            "leave_one_support_out": result.leave_one_support_out.tolist(),
        }

    return {
        "analysis_type": "matched_flow_operator_slope_contrast",
        "estimand_definitions": {
            "sum_slope": "mean complete-curve slope of log(sum-target metric) versus log(support count)",
            "mean_slope": "mean complete-curve slope of log(mean-target metric) versus log(support count)",
            "paired_sum_minus_mean_slope": (
                "mean complete-curve slope of log(sum-target metric / mean-target metric) versus "
                "log(support count), algebraically equal to the paired sum-slope minus mean-slope"
            ),
        },
        "n_bootstrap": n_bootstrap,
        "random_seed": random_seed,
        "random_seeds": {"sum": random_seed, "mean": random_seed + 1, "paired": random_seed + 2},
        "metric": metric, "supports": supports, "partitions": partitions, "training_seeds": seeds,
        "cube_shape": list(sum_cube.shape),
        "sum_slope": summarize(sum_result),
        "mean_slope": summarize(mean_result),
        "paired_sum_minus_mean_slope": summarize(paired_result),
        "semantic_boundary": (
            "sum is a detector-total target and mean is mean detector-flow intensity; neither is claimed "
            "to be a deduplicated conservation-aware regional inflow."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sum-dir", type=Path, required=True)
    parser.add_argument("--mean-dir", type=Path, required=True)
    parser.add_argument("--metric", default="raw_mae_equal")
    parser.add_argument("--supports", type=int, nargs="+", required=True)
    parser.add_argument("--partitions", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--random-seed", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(
        load_result_records(args.sum_dir), load_result_records(args.mean_dir), metric=args.metric,
        supports=args.supports, partitions=args.partitions, seeds=args.seeds,
        random_seed=args.random_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
