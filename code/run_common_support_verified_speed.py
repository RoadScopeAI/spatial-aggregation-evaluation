"""Run direct-coarse versus fine-then-project controls on verified speed data.

For one declared hierarchy and training seed the script trains the fine model
once, trains one direct coarse model per requested coarse support, and evaluates
both predictions on exactly the same raw-unit coarse target and observed-target
mask.  It never lifts a coarse forecast back to fine sensors.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clean_experiment_data import prepare_support
from clean_experiment_runner import TrainingConfig, _denormalize, _predict, build_model, set_seed, write_training_history
from common_support_controls import (paired_common_support_result, project_fine_prediction_to_support,
                                     write_common_support_result)
from fixed_task_controls import adjacency_variants, train_masked_targets
from hierarchical_inference import nested_agglomerative_supports
from resource_audit import graph_audit, parameter_audit, profile_forward_pass
from run_clean_verified_speed import load_verified_speed_and_graph
from verified_data import causal_impute_train_reference, load_verified_registry_entry


def _fit_predict(prepared, model_kind: str, seed: int, config: TrainingConfig):
    set_seed(seed)
    adjacency = adjacency_variants(prepared.graph_normalized, shuffle_seed=seed)["observed"]
    model = build_model(model_kind, prepared.support_count, prepared.train.Y.shape[1], adjacency, config)
    started = time.perf_counter()
    trained, history = train_masked_targets(
        model, prepared.train.X, prepared.train.Y, prepared.validation.X, prepared.validation.Y,
        adjacency, np.arange(prepared.support_count),
        target_observed_train=prepared.train.target_observed,
        target_observed_validation=prepared.validation.target_observed,
        lr=config.learning_rate, max_epochs=config.max_epochs, patience=config.patience,
        batch_size=config.batch_size, device=config.device,
    )
    train_wall_time_sec = time.perf_counter() - started
    prediction = _denormalize(_predict(trained, prepared.test.X, adjacency, config.device, config.batch_size), prepared)
    target = _denormalize(prepared.test.Y, prepared)
    best_index = max(int(history.best_epoch) - 1, 0)
    audit = {
        "graph": asdict(graph_audit(adjacency)),
        "parameters": parameter_audit(trained),
        "best_epoch": int(history.best_epoch),
        "stopped_epoch": int(history.stopped_epoch),
        "train_validation_gap": float(history.train_loss[best_index] - history.validation_loss[best_index]),
        "train_wall_time_sec": float(train_wall_time_sec),
        "profile": profile_forward_pass(
            trained, prepared.test.X[:min(len(prepared.test.X), config.batch_size)],
            adjacency, config.device,
        ),
    }
    return prediction, target, history, audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="primary_dataset_registry.json")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--supports", type=int, nargs="+", required=True)
    parser.add_argument("--coarse-supports", type=int, nargs="+", required=True)
    parser.add_argument("--hierarchy-seed", type=int, default=0)
    parser.add_argument("--edge-weight-jitter", type=float, default=0.)
    parser.add_argument("--model", choices=("dcrnn", "gwn"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    supports = sorted(set(args.supports))
    coarse_supports = sorted(set(args.coarse_supports))
    fine_support = max(supports)
    if fine_support not in supports or any(k not in supports or k >= fine_support for k in coarse_supports):
        raise ValueError("coarse supports must be declared supports strictly below the fine support")
    provenance, entry = load_verified_registry_entry(args.registry, args.dataset)
    series, adjacency = load_verified_speed_and_graph(provenance, entry)
    observed = np.isfinite(series.values_tn)
    raw = causal_impute_train_reference(series.values_tn, train_end=int(.70 * len(series.values_tn)))
    hierarchy = nested_agglomerative_supports(
        adjacency, supports, random_seed=args.hierarchy_seed, edge_weight_jitter=args.edge_weight_jitter,
    )
    supports_prepared = {
        k: prepare_support(raw, adjacency, hierarchy[k], aggregation="mean", weights=None,
                           train_fraction=.70, validation_fraction=.10, lookback=12, horizon=3,
                           observed_tn=observed)
        for k in supports
    }
    config = TrainingConfig(hidden_dim=args.hidden_dim, max_epochs=args.max_epochs, patience=args.patience,
                            batch_size=args.batch_size, device=args.device)
    fine = supports_prepared[fine_support]
    # Validate the common raw target before spending GPU time on paired models.
    fine_target_preflight = _denormalize(fine.test.Y, fine)
    for coarse_support in coarse_supports:
        coarse = supports_prepared[coarse_support]
        if not np.array_equal(fine.test.target_start_indices, coarse.test.target_start_indices):
            raise ValueError("fine and coarse test windows are not chronologically aligned")
        direct_target_preflight = _denormalize(coarse.test.Y, coarse)
        projected_target_preflight = project_fine_prediction_to_support(
            fine_target_preflight, hierarchy[fine_support], hierarchy[coarse_support], "mean",
        )
        difference = float(np.max(np.abs(projected_target_preflight - direct_target_preflight)))
        if difference > 1e-4:
            raise ValueError(f"common-support target preflight failed (max abs diff={difference})")
    if args.preflight_only:
        print(json.dumps({"dataset": args.dataset, "fine_support": fine_support,
                          "coarse_supports": coarse_supports, "target_alignment": "passed"}))
        return
    fine_prediction, fine_target, fine_history, fine_audit = _fit_predict(fine, args.model, args.seed, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    partition = f"nested_agglomerative_j{args.edge_weight_jitter:.3f}_h{args.hierarchy_seed}"
    fine_stem = f"{args.dataset}_{partition}_{args.model}_fine{fine_support}_seed{args.seed}"
    write_training_history(args.output_dir / f"{fine_stem}.history.json", fine_history)
    (args.output_dir / f"{fine_stem}.audit.json").write_text(
        json.dumps(fine_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )

    outputs = []
    for coarse_support in coarse_supports:
        coarse = supports_prepared[coarse_support]
        if not np.array_equal(fine.test.target_start_indices, coarse.test.target_start_indices):
            raise ValueError("fine and coarse test windows are not chronologically aligned")
        direct_prediction, direct_target, direct_history, direct_audit = _fit_predict(coarse, args.model, args.seed, config)
        result = paired_common_support_result(
            dataset=args.dataset, partition_id=partition, training_seed=args.seed, model_kind=args.model,
            aggregation="mean", fine_prediction=fine_prediction, fine_target=fine_target,
            direct_coarse_prediction=direct_prediction, direct_coarse_target=direct_target,
            coarse_target_observed=coarse.test.target_observed, fine_labels=hierarchy[fine_support],
            coarse_labels=hierarchy[coarse_support],
            cluster_sizes=coarse.cluster_sizes,
        )
        stem = f"{args.dataset}_{partition}_{args.model}_direct_k{coarse_support}_fromfine{fine_support}_seed{args.seed}"
        write_common_support_result(args.output_dir / f"{stem}.common_support.result.json", result)
        write_training_history(args.output_dir / f"{stem}.direct.history.json", direct_history)
        (args.output_dir / f"{stem}.direct.audit.json").write_text(
            json.dumps(direct_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        outputs.append(result.__dict__)
    print(json.dumps({"fine_history": fine_history.__dict__, "results": outputs}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()