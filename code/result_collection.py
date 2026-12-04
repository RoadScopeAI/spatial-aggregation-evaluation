"""Strict collection of per-run artifacts into paired hierarchical result cubes."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping
import json

import numpy as np


RUN_KEYS = ("dataset", "support_count", "partition_id", "training_seed", "model_kind", "graph_variant")


def load_result_records(directory: str | Path) -> list[dict]:
    records = []
    for path in sorted(Path(directory).glob("*.result.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        missing = [key for key in RUN_KEYS if key not in record]
        if missing:
            raise ValueError(f"{path} lacks run keys: {missing}")
        record["_path"] = str(path)
        records.append(record)
    return records


def filter_records(records: Iterable[Mapping[str, object]], **conditions: object) -> list[dict]:
    return [dict(record) for record in records if all(record.get(key) == value for key, value in conditions.items())]


def hierarchical_metric_cube(
    records: Iterable[Mapping[str, object]],
    metric: str,
    support_counts: Iterable[int],
    partition_ids: Iterable[str],
    training_seeds: Iterable[int],
) -> np.ndarray:
    """Build an exact (partition, seed, support) cube or fail on incomplete data."""
    supports = list(support_counts)
    partitions = list(partition_ids)
    seeds = list(training_seeds)
    lookup = {}
    expected = {
        (partition, int(seed), int(support))
        for partition in partitions for seed in seeds for support in supports
    }
    for record in records:
        key = (record["partition_id"], int(record["training_seed"]), int(record["support_count"]))
        if key in lookup:
            raise ValueError(f"duplicate result for {key}")
        if metric not in record:
            raise ValueError(f"result lacks metric {metric}: {record.get('_path', '<memory>')}")
        lookup[key] = float(record[metric])
    unexpected = sorted(set(lookup) - expected)
    if unexpected:
        raise ValueError(f"unexpected hierarchical cells: {unexpected[:10]}")
    cube = np.empty((len(partitions), len(seeds), len(supports)), dtype=np.float64)
    missing = []
    for p_index, partition in enumerate(partitions):
        for s_index, seed in enumerate(seeds):
            for k_index, support in enumerate(supports):
                key = (partition, seed, support)
                if key not in lookup:
                    missing.append(key)
                else:
                    cube[p_index, s_index, k_index] = lookup[key]
    if missing:
        raise ValueError(f"incomplete hierarchical cube; first missing cells: {missing[:10]}")
    if not np.isfinite(cube).all() or np.any(cube <= 0):
        raise ValueError("metric cube must be positive and finite for log-slope inference")
    return cube


def paired_records(
    numerator: Iterable[Mapping[str, object]],
    denominator: Iterable[Mapping[str, object]],
) -> list[tuple[dict, dict]]:
    """Align two condition families on every run key before calculating ratios."""
    def make_lookup(records):
        lookup = {}
        for record in records:
            key = tuple(record[key] for key in ("dataset", "support_count", "partition_id", "training_seed"))
            if key in lookup:
                raise ValueError(f"duplicate paired condition key: {key}")
            lookup[key] = dict(record)
        return lookup

    left = make_lookup(numerator)
    right = make_lookup(denominator)
    if set(left) != set(right):
        only_left = sorted(set(left) - set(right))[:5]
        only_right = sorted(set(right) - set(left))[:5]
        raise ValueError(f"unpaired condition records; numerator-only={only_left}, denominator-only={only_right}")
    return [(left[key], right[key]) for key in sorted(left)]
