"""Run one verified fixed-fine-target graph-context condition for a speed dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clean_experiment_data import prepare_support
from clean_experiment_runner import TrainingConfig, match_graph_free_temporal_capacity, run_fixed_task_condition
from fixed_task_controls import fixed_target_mae, graph_expanded_contexts
from run_clean_verified_speed import load_verified_speed_and_graph
from verified_data import causal_impute_train_reference, load_verified_registry_entry


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="primary_dataset_registry.json")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--target-count", type=int, default=10)
    parser.add_argument("--target-seed", type=int, default=17)
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--target-set-id")
    parser.add_argument("--contexts", type=int, nargs="+", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--model", choices=["dcrnn", "gwn", "adaptive_gwn", "graph_free_attention", "temporal_lstm"], required=True)
    parser.add_argument("--graph", choices=["observed", "identity", "shuffled", "graph_off", "graph_free"], default="observed")
    parser.add_argument("--match-temporal-to", choices=["dcrnn", "gwn"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model == "temporal_lstm" and args.match_temporal_to is None:
        raise ValueError("temporal_lstm requires --match-temporal-to dcrnn|gwn")
    if args.model != "temporal_lstm" and args.match_temporal_to is not None:
        raise ValueError("--match-temporal-to is valid only for temporal_lstm")
    if args.model == "adaptive_gwn" and args.graph not in ("observed", "graph_off"):
        raise ValueError("adaptive_gwn supports only observed and graph_off contrasts")
    if args.model == "graph_free_attention" and args.graph != "graph_free":
        raise ValueError("graph_free_attention requires --graph graph_free")
    if args.model != "graph_free_attention" and args.graph == "graph_free":
        raise ValueError("--graph graph_free is reserved for graph_free_attention")
    if args.context not in args.contexts:
        raise ValueError("--context must be included in --contexts")
    provenance, entry = load_verified_registry_entry(args.registry, args.dataset)
    series, adjacency = load_verified_speed_and_graph(provenance, entry)
    observed_tn = np.isfinite(series.values_tn)
    raw_tn = causal_impute_train_reference(series.values_tn, train_end=int(.70 * len(series.values_tn)))
    labels = np.arange(adjacency.shape[0], dtype=np.int64)
    prepared = prepare_support(
        raw_tn, adjacency, labels, aggregation="mean", weights=None,
        train_fraction=.70, validation_fraction=.10, lookback=12, horizon=3, observed_tn=observed_tn,
    )
    target_design = None
    if args.target_manifest is not None:
        if not args.target_set_id:
            raise ValueError("--target-manifest requires --target-set-id")
        manifest = json.loads(args.target_manifest.read_text(encoding="utf-8"))
        if manifest.get("dataset") != args.dataset:
            raise ValueError("target manifest dataset does not match --dataset")
        matches = [item for item in manifest["target_sets"] if item["target_set_id"] == args.target_set_id]
        if len(matches) != 1:
            raise ValueError(f"target set {args.target_set_id!r} is missing or duplicated")
        target_design = matches[0]
        target_nodes = np.asarray(target_design["node_indices"], dtype=np.int64)
        if len(target_nodes) != args.target_count or len(np.unique(target_nodes)) != args.target_count:
            raise ValueError("target manifest does not contain the declared number of unique targets")
    else:
        target_nodes = np.sort(np.random.default_rng(args.target_seed).choice(adjacency.shape[0], args.target_count, replace=False))
    view = graph_expanded_contexts(prepared.graph_normalized, target_nodes, args.contexts)[args.context]
    config = TrainingConfig(
        hidden_dim=args.hidden_dim, max_epochs=args.max_epochs, patience=args.patience,
        batch_size=args.batch_size, device=args.device,
    )
    capacity_match = None
    if args.model == "temporal_lstm":
        context_adjacency = prepared.graph_normalized[np.ix_(view.context_nodes, view.context_nodes)]
        config, capacity_match = match_graph_free_temporal_capacity(
            args.match_temporal_to, len(view.context_nodes), prepared.train.Y.shape[1], context_adjacency, config,
        )
    outcome = run_fixed_task_condition(
        X_train=prepared.train.X, Y_train=prepared.train.Y,
        X_validation=prepared.validation.X, Y_validation=prepared.validation.Y,
        X_test=prepared.test.X, Y_test=prepared.test.Y,
        full_adjacency_nn=prepared.graph_normalized,
        view=view, model_kind=args.model, graph_variant=args.graph, config=config,
        training_seed=args.seed,
        shuffle_seed=args.shuffle_seed,
        target_observed_train=prepared.train.target_observed,
        target_observed_validation=prepared.validation.target_observed,
        target_observed_test=prepared.test.target_observed,
        return_outputs=True,
    )
    context = view.context_nodes
    mean, std = prepared.scaler.mean[:, context], prepared.scaler.std[:, context]
    prediction_raw = outcome.pop("prediction_normalized") * std + mean
    target_raw = outcome.pop("target_normalized") * std + mean
    target_observed = outcome.pop("target_observed")
    training_history = outcome.pop("training_history")
    raw_mae = fixed_target_mae(prediction_raw, target_raw, view.target_positions, target_observed)
    payload = {
        **outcome, "dataset": args.dataset, "missing_policy": entry["missing_policy"],
        "training_seed": args.seed, "shuffle_seed": args.shuffle_seed,
        "seed_control_protocol": "explicit_v1", "target_seed": args.target_seed,
        "target_set_id": args.target_set_id or f"legacy_seed_{args.target_seed}",
        "target_design": target_design,
        "target_node_ids": target_nodes.tolist(), "context_node_ids": context.tolist(),
        "fixed_target_raw_mae_mph": raw_mae, "aggregation": "none_fixed_fine_target",
    }
    if capacity_match is not None:
        payload["capacity_match"] = asdict(capacity_match)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target_tag = args.target_set_id or f"legacyseed{args.target_seed}"
    stem = f"{args.dataset}_fixed_target{args.target_count}_{target_tag}_context{args.context}_{args.model}_{args.graph}_seed{args.seed}"
    (args.output_dir / f"{stem}.result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output_dir / f"{stem}.history.json").write_text(json.dumps(training_history, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    audit_payload = {
        "dataset": args.dataset, "support_id": f"fixed_target{args.target_count}_context{args.context}",
        "partition_id": f"fixed_target_seed{args.target_seed}", "training_seed": args.seed,
        "best_epoch": payload["best_epoch"], "stopped_epoch": payload["stopped_epoch"], **payload["resource_audit"],
    }
    (args.output_dir / f"{stem}.audit.json").write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
