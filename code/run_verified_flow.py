"""Provenance-gated PeMS04 detector-flow aggregation runner."""
from __future__ import annotations
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
from clean_experiment_data import prepare_support
from clean_experiment_runner import TrainingConfig, match_graph_free_temporal_capacity, run_aggregation_condition
from hierarchical_inference import nested_agglomerative_supports
from verified_data import load_pems_npz_feature, load_verified_registry_entry

def load_pems04_distance_kernel(path: str | Path, expected_nodes: int) -> np.ndarray:
    """Build a directed RBF graph from the hash-locked source distance CSV."""
    rows = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["from", "to", "cost"]:
            raise ValueError("PeMS04 distance graph must use header from,to,cost")
        for row in reader:
            source, target, cost = int(row["from"]), int(row["to"]), float(row["cost"])
            if not (0 <= source < expected_nodes and 0 <= target < expected_nodes):
                raise ValueError("distance edge contains an out-of-range sensor index")
            if not np.isfinite(cost) or cost <= 0:
                raise ValueError("distance edge cost must be finite and positive")
            rows.append((source, target, cost))
    if not rows:
        raise ValueError("PeMS04 distance graph has no edges")
    scale = float(np.std([cost for _, _, cost in rows]))
    if scale <= 0:
        raise ValueError("distance costs must have nonzero variation")
    adjacency = np.zeros((expected_nodes, expected_nodes), dtype=np.float64)
    for source, target, cost in rows:
        adjacency[source, target] = np.exp(-((cost / scale) ** 2))
    return adjacency

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="primary_dataset_registry.json")
    parser.add_argument("--dataset", default="PeMS04-Flow")
    parser.add_argument("--supports", type=int, nargs="+", required=True)
    parser.add_argument("--hierarchy-seed", type=int, default=0)
    parser.add_argument("--edge-weight-jitter", type=float, default=0.0)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--model", choices=["dcrnn", "temporal_lstm"], required=True)
    parser.add_argument("--graph", choices=["observed", "identity", "shuffled", "graph_off"], default="observed")
    parser.add_argument("--match-temporal-to", choices=["dcrnn"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--flow-aggregation", choices=["sum", "mean"], required=True)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()
def semantics(aggregation: str) -> dict[str, str]:
    if aggregation == "sum":
        return {
            "target": "sum of source-reported detector flows within each support cell",
            "boundary": "detector-total only; not a deduplicated regional inflow or conservation claim",
        }
    return {
        "target": "unweighted mean of source-reported detector flows within each support cell",
        "boundary": "mean detector-flow intensity; not a regional total",
    }

def main() -> None:
    args = parse_args()
    if args.model == "temporal_lstm" and args.match_temporal_to is None:
        raise ValueError("temporal_lstm requires --match-temporal-to dcrnn")
    if args.model != "temporal_lstm" and args.match_temporal_to is not None:
        raise ValueError("--match-temporal-to is valid only for temporal_lstm")
    provenance, entry = load_verified_registry_entry(args.registry, args.dataset)
    if entry.get("raw_format") != "pems_npz" or entry.get("feature_index") != 0:
        raise ValueError("PeMS04 flow entry must declare NPZ channel 0")
    if entry.get("missing_policy") != "preserve_zero; no separate missing sentinel in release":
        raise ValueError("flow runner requires the declared preserve-zero policy")
    series = load_pems_npz_feature(provenance, feature_index=0, missing_policy="preserve")
    if not np.isfinite(series.values_tn).all():
        raise ValueError("the verified PeMS04 release must be finite before aggregation")
    adjacency = load_pems04_distance_kernel(entry["graph_path"], series.values_tn.shape[1])
    hierarchy = nested_agglomerative_supports(
        adjacency, args.supports, random_seed=args.hierarchy_seed, edge_weight_jitter=args.edge_weight_jitter,
    )
    if args.k not in hierarchy:
        raise ValueError("requested k is not present in the declared hierarchy")
    prepared = prepare_support(
        series.values_tn, adjacency, hierarchy[args.k], aggregation=args.flow_aggregation, weights=None,
        train_fraction=.70, validation_fraction=.10, lookback=12, horizon=3,
        observed_tn=np.ones(series.values_tn.shape, dtype=bool),
    )
    config = TrainingConfig(hidden_dim=args.hidden_dim, max_epochs=args.max_epochs, patience=args.patience,
                            batch_size=args.batch_size, device=args.device)
    capacity_match = None
    if args.model == "temporal_lstm":
        config, capacity_match = match_graph_free_temporal_capacity(
            "dcrnn", prepared.support_count, prepared.train.Y.shape[1], prepared.graph_normalized, config,
        )
    result = run_aggregation_condition(
        dataset=args.dataset,
        partition_id=f"nested_agglomerative_j{args.edge_weight_jitter:.3f}_h{args.hierarchy_seed}",
        training_seed=args.seed, model_kind=args.model, graph_variant=args.graph, prepared=prepared,
        config=config, output_directory=args.output_dir, seasonal_period=288,
    )
    stem = f"{result.dataset}_{result.partition_id}_{result.model_kind}_{result.graph_variant}_k{result.support_count}_seed{result.training_seed}"
    result_path = args.output_dir / f"{stem}.result.json"
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["flow_target_semantics"] = semantics(args.flow_aggregation)
    payload["support_preparation_protocol"] = {
        "aggregation_space": "raw_source_units_before_scaling",
        "normalization_order": "aggregate_then_fit_train_scaler",
        "scaler_fit": "support_specific_training_split_only",
        "evaluation_space": "raw_source_units_after_inverse_transform",
    }
    payload["source_feature"] = entry["feature_name"]
    payload["source_feature_index"] = entry["feature_index"]
    payload["zero_policy"] = entry["missing_policy"]
    if capacity_match is not None:
        payload["capacity_match"] = asdict(capacity_match)
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
