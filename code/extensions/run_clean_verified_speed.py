"""Run one clean aggregation condition on a verified traffic-speed benchmark.

Only registry entries with status=verified are accepted. The runner supports the
hash-locked DCRNN HDF5 and archival CSV formats, and rejects a graph whose
sensor IDs are not exactly aligned to the time-series columns.
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clean_experiment_data import prepare_support
from clean_experiment_runner import TrainingConfig, match_graph_free_temporal_capacity, run_aggregation_condition
from hierarchical_inference import nested_agglomerative_supports
from verified_data import (
    causal_impute_train_reference,
    load_dcrnn_csv,
    load_dcrnn_hdf5,
    load_pems_bay_length_weights,
    load_verified_registry_entry,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="primary_dataset_registry.json")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--supports", type=int, nargs="+", required=True)
    parser.add_argument("--hierarchy-seed", type=int, default=0)
    parser.add_argument("--edge-weight-jitter", type=float, default=0.0)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--model", choices=["dcrnn", "gwn", "temporal_lstm"], required=True)
    parser.add_argument("--graph", choices=["observed", "identity", "shuffled", "graph_off"], default="observed")
    parser.add_argument("--match-temporal-to", choices=["dcrnn", "gwn"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--speed-aggregation", choices=["mean", "length_weighted"], default="mean")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def load_verified_speed_and_graph(provenance, entry: dict):
    """Load a declared speed release and reject graph/data order mismatches."""
    if entry.get("missing_policy") != "zero_as_missing_primary; preserve_zero_sensitivity_only":
        raise ValueError("primary runner requires the declared zero-as-missing policy")
    raw_format = entry.get("raw_format", "dcrnn_hdf5")
    if raw_format == "dcrnn_hdf5":
        series = load_dcrnn_hdf5(provenance, "zero_as_missing")
    elif raw_format == "dcrnn_csv":
        series = load_dcrnn_csv(provenance, "zero_as_missing")
    else:
        raise ValueError(f"unsupported verified speed format: {raw_format!r}")
    with Path(entry["graph_path"]).open("rb") as handle:
        # Legacy DCRNN pickles carry NumPy dtype metadata deprecated in NumPy 2.4.
        # The decoded adjacency is immediately cast and validated below.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)
            graph_sensor_ids, _, adjacency = pickle.load(handle, encoding="latin1")
    graph_ids = [item.decode() if isinstance(item, bytes) else str(item) for item in graph_sensor_ids]
    if graph_ids != series.sensor_ids:
        raise ValueError("graph sensor IDs and time-series columns are not exactly aligned")
    adjacency = np.asarray(adjacency, dtype=np.float64)
    if adjacency.shape != (len(series.sensor_ids), len(series.sensor_ids)):
        raise ValueError("graph shape does not match verified speed columns")
    return series, adjacency


def main() -> None:
    args = parse_args()
    if args.model == "temporal_lstm" and args.match_temporal_to is None:
        raise ValueError("temporal_lstm requires --match-temporal-to dcrnn|gwn")
    if args.model != "temporal_lstm" and args.match_temporal_to is not None:
        raise ValueError("--match-temporal-to is valid only for temporal_lstm")
    provenance, entry = load_verified_registry_entry(args.registry, args.dataset)
    series, adjacency = load_verified_speed_and_graph(provenance, entry)
    observed_tn = np.isfinite(series.values_tn)
    raw_tn = causal_impute_train_reference(series.values_tn, train_end=int(.70 * len(series.values_tn)))
    hierarchy = nested_agglomerative_supports(
        adjacency, args.supports, random_seed=args.hierarchy_seed, edge_weight_jitter=args.edge_weight_jitter,
    )
    if args.k not in hierarchy:
        raise ValueError(f"requested k={args.k} is not present in the declared hierarchy")
    if args.speed_aggregation == "length_weighted":
        if args.dataset != "PeMS-Bay":
            raise ValueError("length-weighted sensitivity requires verified PeMS-Bay length metadata")
        aggregation, weights = "weighted_mean", load_pems_bay_length_weights(entry, series.sensor_ids)
    else:
        aggregation, weights = "mean", None
    prepared = prepare_support(
        raw_tn, adjacency, hierarchy[args.k], aggregation=aggregation, weights=weights,
        train_fraction=.70, validation_fraction=.10, lookback=12, horizon=3, observed_tn=observed_tn,
    )
    config = TrainingConfig(
        hidden_dim=args.hidden_dim, max_epochs=args.max_epochs, patience=args.patience,
        batch_size=args.batch_size, device=args.device,
    )
    capacity_match = None
    if args.model == "temporal_lstm":
        config, capacity_match = match_graph_free_temporal_capacity(
            args.match_temporal_to, prepared.support_count, prepared.train.Y.shape[1], prepared.graph_normalized, config,
        )
    result = run_aggregation_condition(
        dataset=args.dataset,
        partition_id=f"nested_agglomerative_j{args.edge_weight_jitter:.3f}_h{args.hierarchy_seed}",
        training_seed=args.seed,
        model_kind=args.model,
        graph_variant=args.graph,
        prepared=prepared,
        config=config,
        output_directory=args.output_dir,
        seasonal_period=288,
        save_predictions=args.save_predictions,
    )
    payload = asdict(result)
    if capacity_match is not None:
        payload["capacity_match"] = asdict(capacity_match)
        stem = f"{result.dataset}_{result.partition_id}_{result.model_kind}_{result.graph_variant}_k{result.support_count}_seed{result.training_seed}"
        (args.output_dir / f"{stem}.result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
