"""Paired capacity sensitivity analysis at coarse, middle, and fine supports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from result_collection import filter_records, load_result_records, paired_records


_METRICS = ("raw_mae_equal", "persistence_relative_mae", "best_epoch", "stopped_epoch", "train_wall_time_sec")


def _index(records: list[dict], supports: list[int], partition: str, seeds: list[int]) -> list[dict]:
    filtered = [row for row in records if int(row["support_count"]) in supports and row["partition_id"] == partition and int(row["training_seed"]) in seeds]
    expected = {(support, seed) for support in supports for seed in seeds}
    actual = {(int(row["support_count"]), int(row["training_seed"])) for row in filtered}
    if actual != expected:
        raise ValueError(f"capacity result cube incomplete; missing={sorted(expected - actual)} extra={sorted(actual - expected)}")
    return filtered


def _bootstrap_ci(delta: np.ndarray, *, draws: int, random_seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(random_seed)
    values = np.asarray(delta, dtype=float)
    samples = np.array([values[rng.integers(0, len(values), size=len(values))].mean() for _ in range(draws)])
    return float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def analyze(
    reference_dir: str | Path, alternative_dir: str | Path, *, model: str, supports: list[int],
    partition: str, seeds: list[int], bootstrap: int = 2000, random_seed: int = 0,
) -> dict:
    reference = _index(filter_records(load_result_records(reference_dir), model_kind=model, graph_variant="observed"), supports, partition, seeds)
    alternative = _index(filter_records(load_result_records(alternative_dir), model_kind=model, graph_variant="observed"), supports, partition, seeds)
    pairs = paired_records(reference, alternative)
    by_support = {}
    for support in supports:
        selected = [(left, right) for left, right in pairs if int(left["support_count"]) == support]
        by_support[str(support)] = {}
        for metric in _METRICS:
            left = np.asarray([float(item[0][metric]) for item in selected])
            right = np.asarray([float(item[1][metric]) for item in selected])
            delta = right - left
            low, high = _bootstrap_ci(delta, draws=bootstrap, random_seed=random_seed + support)
            by_support[str(support)][metric] = {
                "reference_mean": float(left.mean()), "alternative_mean": float(right.mean()),
                "alternative_minus_reference_mean": float(delta.mean()),
                "bootstrap_ci_low": low, "bootstrap_ci_high": high,
            }
    return {
        "analysis_type": "descriptive_paired_capacity_sensitivity",
        "warning": (
            "This is a selected-support capacity sensitivity, not a per-support hyperparameter search or a leaderboard reproduction."
        ),
        "model": model, "support_counts": supports, "partition_id": partition, "training_seeds": seeds,
        "n_bootstrap": bootstrap, "random_seed": random_seed,
        "support_results": by_support,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--alternative-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("dcrnn", "gwn"), required=True)
    parser.add_argument("--supports", type=int, nargs="+", required=True)
    parser.add_argument("--partition", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(args.reference_dir, args.alternative_dir, model=args.model, supports=args.supports,
                      partition=args.partition, seeds=args.seeds, bootstrap=args.bootstrap, random_seed=args.random_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()