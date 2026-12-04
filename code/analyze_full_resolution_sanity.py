"""Full-resolution sanity summaries from the unperturbed hierarchy only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiment_manifest import SUPPORTS, TRAINING_SEEDS
from result_collection import load_result_records


REFERENCE_PARTITION = "nested_agglomerative_j0.000_h0"


def analyze(records: list[dict], *, dataset: str, model: str) -> dict:
    full_support = max(SUPPORTS[dataset])
    selected = [
        record for record in records
        if record.get("dataset") == dataset
        and record.get("model_kind") == model
        and record.get("partition_id") == REFERENCE_PARTITION
        and int(record.get("support_count", -1)) == full_support
        and int(record.get("training_seed", -1)) in TRAINING_SEEDS
        and record.get("graph_variant") == "observed"
        and record.get("aggregation") == "mean"
    ]
    by_seed = {}
    for record in selected:
        seed = int(record["training_seed"])
        if seed in by_seed:
            raise ValueError(f"duplicate full-resolution seed {seed} for {dataset}/{model}")
        by_seed[seed] = float(record["raw_mae_equal"])
    missing = sorted(set(TRAINING_SEEDS) - set(by_seed))
    if missing:
        raise ValueError(f"missing full-resolution seeds for {dataset}/{model}: {missing}")
    values = np.array([by_seed[seed] for seed in TRAINING_SEEDS], dtype=float)
    return {
        "dataset": dataset,
        "model_kind": model,
        "partition_id": REFERENCE_PARTITION,
        "support_count": full_support,
        "training_seeds": list(TRAINING_SEEDS),
        "raw_mae_equal_by_seed": values.tolist(),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "evaluation_note": (
            "Raw mph MAE averaged over the declared three-step forecast output. Published horizon-specific "
            "numbers are cited separately and are not treated as an exactly matched statistical comparator."
        ),
    }


def analyze_all(result_directories: list[Path]) -> dict:
    records = [record for directory in result_directories for record in load_result_records(directory)]
    return {
        "analysis_type": "unperturbed_full_resolution_five_seed_sanity",
        "families": [
            analyze(records, dataset=dataset, model=model)
            for dataset in SUPPORTS for model in ("dcrnn", "gwn")
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze_all(args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
