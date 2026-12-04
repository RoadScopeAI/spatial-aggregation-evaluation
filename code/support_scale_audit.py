"""Observed-training-target scale audits for every declared speed support.

Scale normalization is a property of the support and target operator, not of a
trained forecasting model.  This module therefore constructs one auditable
record per dataset, hierarchy, and support from hash-verified source data.  It
never reads validation/test targets and excludes causally imputed values from
all scale estimates.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clean_experiment_data import prepare_support
from experiment_manifest import HIERARCHIES, SUPPORTS, RunCell
from hierarchical_inference import nested_agglomerative_supports
from run_clean_verified_speed import load_verified_speed_and_graph
from verified_data import causal_impute_train_reference, load_verified_registry_entry


SCALE_NAMES = ("std", "iqr", "mad", "q05_q95")
SCALE_SCHEMA_VERSION = 1


def expected_scale_keys() -> set[tuple[str, str, int]]:
    keys = set()
    for dataset, supports in SUPPORTS.items():
        for hierarchy_seed, jitter in HIERARCHIES:
            partition_id = RunCell(dataset, "dcrnn", hierarchy_seed, jitter, 0, supports[0]).partition_id
            for support in supports:
                keys.add((dataset, partition_id, int(support)))
    return keys


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.shape != weights.shape or np.any(weights <= 0):
        raise ValueError("scale values and positive cluster weights must align")
    return float(np.average(values, weights=weights))


def support_scale_record(dataset: str, partition_id: str, prepared) -> dict:
    scales = prepared.scales
    cluster_sizes = np.asarray(prepared.cluster_sizes, dtype=np.float64)
    record = {
        "schema_version": SCALE_SCHEMA_VERSION,
        "dataset": dataset,
        "partition_id": partition_id,
        "support_count": int(prepared.support_count),
        "aggregation": prepared.aggregation,
        "scale_source": "observed targets in chronological 70% training split only",
        "missing_semantics": "imputed model inputs excluded from target-scale statistics",
        "cluster_sizes": cluster_sizes.astype(int).tolist(),
        "node_observed_counts": np.asarray(scales["node_observed_count"], dtype=int).tolist(),
        "pooled": {},
        "equal_mean_node": {},
        "size_weighted_mean_node": {},
        "node_scales": {},
    }
    for name in SCALE_NAMES:
        pooled = float(scales[f"pooled_{name}"])
        node = np.asarray(scales[f"node_{name}"], dtype=np.float64)
        if node.shape != cluster_sizes.shape:
            raise ValueError(f"node {name} scale does not align with support cells")
        record["pooled"][name] = pooled
        record["equal_mean_node"][name] = float(node.mean())
        record["size_weighted_mean_node"][name] = _weighted_mean(node, cluster_sizes)
        record["node_scales"][name] = node.tolist()
    validate_scale_record(record)
    return record


def validate_scale_record(record: dict) -> None:
    if int(record.get("schema_version", -1)) != SCALE_SCHEMA_VERSION:
        raise ValueError("unsupported support-scale schema")
    if record.get("aggregation") != "mean":
        raise ValueError("primary speed scale audit requires mean aggregation")
    node_count = int(record["support_count"])
    if node_count <= 0:
        raise ValueError("support_count must be positive")
    cluster_sizes = np.asarray(record["cluster_sizes"], dtype=np.float64)
    observed_counts = np.asarray(record["node_observed_counts"], dtype=np.int64)
    if cluster_sizes.shape != (node_count,) or observed_counts.shape != (node_count,):
        raise ValueError("cluster and observation arrays must match support_count")
    if np.any(cluster_sizes <= 0) or np.any(observed_counts < 2):
        raise ValueError("every support cell needs positive mass and at least two observations")
    for family in ("pooled", "equal_mean_node", "size_weighted_mean_node"):
        values = np.asarray([record[family][name] for name in SCALE_NAMES], dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{family} scales must be positive and finite")
    for name in SCALE_NAMES:
        values = np.asarray(record["node_scales"][name], dtype=np.float64)
        if values.shape != (node_count,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"node {name} scales must be positive, finite, and complete")


def verify_scale_records(records: list[dict]) -> dict:
    expected = expected_scale_keys()
    observed: dict[tuple[str, str, int], list[int]] = {}
    malformed = []
    for index, record in enumerate(records):
        try:
            key = (record["dataset"], record["partition_id"], int(record["support_count"]))
            validate_scale_record(record)
        except (KeyError, TypeError, ValueError) as exc:
            malformed.append({"index": index, "error": str(exc)})
            continue
        if key in expected:
            observed.setdefault(key, []).append(index)
    missing = sorted(expected - observed.keys())
    duplicates = {str(key): indices for key, indices in observed.items() if len(indices) > 1}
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


def build_scale_audit(registry: str | Path) -> dict:
    records = []
    provenance_records = {}
    for dataset, supports in SUPPORTS.items():
        provenance, entry = load_verified_registry_entry(registry, dataset)
        provenance_records[dataset] = {
            "source_url": provenance.source_url,
            "source_version": provenance.source_version,
            "raw_sha256": provenance.raw_sha256,
            "graph_sha256": provenance.graph_sha256,
            "feature_name": provenance.feature_name,
            "units": provenance.units,
            "missing_policy": entry["missing_policy"],
        }
        series, adjacency = load_verified_speed_and_graph(provenance, entry)
        observed = np.isfinite(series.values_tn)
        train_end = int(.70 * len(series.values_tn))
        raw = causal_impute_train_reference(series.values_tn, train_end=train_end)
        for hierarchy_seed, jitter in HIERARCHIES:
            hierarchy = nested_agglomerative_supports(
                adjacency, supports, random_seed=hierarchy_seed, edge_weight_jitter=jitter,
            )
            partition_id = RunCell(dataset, "dcrnn", hierarchy_seed, jitter, 0, supports[0]).partition_id
            for support in supports:
                prepared = prepare_support(
                    raw, adjacency, hierarchy[support], aggregation="mean", weights=None,
                    train_fraction=.70, validation_fraction=.10, lookback=12, horizon=3,
                    observed_tn=observed,
                )
                records.append(support_scale_record(dataset, partition_id, prepared))
    verification = verify_scale_records(records)
    if not verification["valid"]:
        raise RuntimeError(f"support-scale audit incomplete: {verification}")
    return {
        "schema_version": SCALE_SCHEMA_VERSION,
        "analysis_type": "observed_training_target_support_scale_audit",
        "source_provenance": provenance_records,
        "records": records,
        "verification": verification,
    }


def load_scale_audit(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    verification = verify_scale_records(payload.get("records", []))
    if not verification["valid"]:
        raise ValueError(f"invalid support-scale audit: {verification}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, default=Path("primary_dataset_registry.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        payload = load_scale_audit(args.output)
    else:
        payload = build_scale_audit(args.registry)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload["verification"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
