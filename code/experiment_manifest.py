"""Pre-registered run manifests and strict result-cube verification."""

from __future__ import annotations

import argparse
import json

import numpy as np
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


HIERARCHIES = ((0, 0.0), (101, 0.03), (202, 0.03), (303, 0.03), (404, 0.03))
TRAINING_SEEDS = tuple(range(5))
SUPPORTS = {
    "METR-LA": (20, 40, 80, 160, 207),
    "PeMS-Bay": (20, 40, 80, 160, 325),
}
MODELS = ("dcrnn", "gwn")
PRIMARY_REQUIRED_METRICS = (
    "raw_mae_equal",
    "raw_mae_size_weighted",
    "persistence_mae_equal",
    "historical_mean_mae_equal",
    "seasonal_naive_mae_equal",
    "persistence_relative_mae",
)


@dataclass(frozen=True)
class RunCell:
    dataset: str
    model_kind: str
    hierarchy_seed: int
    edge_weight_jitter: float
    training_seed: int
    support_count: int
    graph_variant: str = "observed"
    aggregation: str = "mean"

    @property
    def partition_id(self) -> str:
        return f"nested_agglomerative_j{self.edge_weight_jitter:.3f}_h{self.hierarchy_seed}"

    @property
    def key(self) -> tuple[object, ...]:
        return (
            self.dataset, self.model_kind, self.partition_id, self.training_seed,
            self.support_count, self.graph_variant, self.aggregation,
        )

    @property
    def result_stem(self) -> str:
        return (
            f"{self.dataset}_{self.partition_id}_{self.model_kind}_{self.graph_variant}_"
            f"k{self.support_count}_seed{self.training_seed}"
        )


def primary_speed_cells(
    datasets: Iterable[str] = tuple(SUPPORTS),
    models: Iterable[str] = MODELS,
) -> list[RunCell]:
    cells = []
    for dataset in datasets:
        if dataset not in SUPPORTS:
            raise ValueError(f"unsupported primary dataset: {dataset}")
        for model in models:
            if model not in MODELS:
                raise ValueError(f"unsupported primary model: {model}")
            for hierarchy_seed, jitter in HIERARCHIES:
                for training_seed in TRAINING_SEEDS:
                    for support in SUPPORTS[dataset]:
                        cells.append(RunCell(dataset, model, hierarchy_seed, jitter, training_seed, support))
    keys = [cell.key for cell in cells]
    if len(keys) != len(set(keys)):
        raise RuntimeError("generated manifest contains duplicate cells")
    return cells


def result_key(payload: dict) -> tuple[object, ...]:
    return (
        payload["dataset"], payload["model_kind"], payload["partition_id"],
        int(payload["training_seed"]), int(payload["support_count"]),
        payload["graph_variant"], payload["aggregation"],
    )


def validate_primary_result(payload: dict) -> None:
    missing = [name for name in PRIMARY_REQUIRED_METRICS if name not in payload]
    if missing:
        raise ValueError(f"missing required revision metrics: {missing}")
    values = [float(payload[name]) for name in PRIMARY_REQUIRED_METRICS]
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError("required revision metrics must be positive and finite")
    if int(payload.get("best_epoch", -1)) < 0 or int(payload.get("stopped_epoch", -1)) < 0:
        raise ValueError("best_epoch and stopped_epoch are required")


def verify_cube(cells: list[RunCell], result_files: Iterable[Path]) -> dict:
    expected = {cell.key: cell for cell in cells}
    observed: dict[tuple[object, ...], list[str]] = {}
    malformed = []
    malformed_keys: set[tuple[object, ...]] = set()
    for path in result_files:
        key = None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = result_key(payload)
            validate_primary_result(payload)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            entry = {"path": str(path), "error": str(exc)}
            if key in expected:
                malformed_keys.add(key)
                entry["cell"] = asdict(expected[key])
            malformed.append(entry)
            continue
        if key in expected:
            observed.setdefault(key, []).append(str(path))
    missing_keys = expected.keys() - observed.keys() - malformed_keys
    missing = [asdict(expected[key]) for key in missing_keys]
    duplicates = [
        {"cell": asdict(expected[key]), "paths": paths}
        for key, paths in observed.items() if len(paths) > 1
    ]
    return {
        "expected_cells": len(expected),
        "complete_cells": len(observed),
        "missing_count": len(missing),
        "duplicate_count": len(duplicates),
        "malformed_count": len(malformed),
        "valid": not missing and not duplicates and not malformed,
        "missing": missing,
        "duplicates": duplicates,
        "malformed": malformed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-output", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, nargs="+")
    parser.add_argument("--verification-output", type=Path)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    cells = primary_speed_cells()
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(
        json.dumps({"schema_version": 1, "cells": [asdict(cell) for cell in cells]}, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.results_dir is None:
        print(json.dumps({"manifest_cells": len(cells)}))
        return
    result_files = [
        path
        for directory in args.results_dir
        for path in directory.rglob("*.result.json")
    ]
    report = verify_cube(cells, result_files)
    report["admitted_result_directories"] = [str(path) for path in args.results_dir]
    if args.verification_output:
        args.verification_output.parent.mkdir(parents=True, exist_ok=True)
        args.verification_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    displayed = (
        {key: report[key] for key in (
            "expected_cells", "complete_cells", "missing_count",
            "duplicate_count", "malformed_count", "valid",
        )}
        if args.summary_only else report
    )
    print(json.dumps(displayed, indent=2, sort_keys=True))
    if not report["valid"] and not args.allow_missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
