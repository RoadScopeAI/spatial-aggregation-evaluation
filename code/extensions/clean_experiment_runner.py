"""Execution layer for clean aggregation and fixed-task identifiability studies.

This module separates two estimands:
1. support-changing aggregation curves; and
2. fixed-target context curves measuring graph-specific uplift.
They must never be pooled into one slope analysis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal
import json
import random
import time

import numpy as np

from clean_experiment_data import PreparedSupport
from clean_support_pipeline import persistence_relative_mae, weighted_mae
from fixed_task_controls import (
    ContextView,
    adjacency_variants,
    fixed_target_mae,
    graph_expanded_contexts,
    graph_uplift,
    restrict_context,
    train_masked_targets,
)
from resource_audit import RunAudit, graph_audit, parameter_audit, profile_forward_pass, write_run_audit
from temporal_baselines import historical_mean_forecast, last_value_forecast, seasonal_naive_forecast


GraphVariant = Literal["observed", "identity", "shuffled", "graph_off", "graph_free"]
ModelKind = Literal["dcrnn", "gwn", "adaptive_gwn", "graph_free_attention", "temporal_lstm"]


@dataclass(frozen=True)
class TrainingConfig:
    hidden_dim: int = 64
    max_epochs: int = 100
    patience: int = 15
    learning_rate: float = 1e-3
    batch_size: int = 128
    device: str = "cuda"


@dataclass(frozen=True)
class AggregationResult:
    dataset: str
    support_count: int
    partition_id: str
    training_seed: int
    model_kind: str
    graph_variant: str
    aggregation: str
    raw_mae_equal: float
    raw_mae_size_weighted: float
    persistence_mae_equal: float
    historical_mean_mae_equal: float
    seasonal_naive_mae_equal: float
    persistence_relative_mae: float
    pooled_std_relative_mae: float
    pooled_iqr_relative_mae: float
    pooled_mad_relative_mae: float
    pooled_q05_q95_relative_mae: float
    node_std_relative_mae: float
    node_iqr_relative_mae: float
    node_mad_relative_mae: float
    node_q05_q95_relative_mae: float
    best_epoch: int
    stopped_epoch: int
    train_wall_time_sec: float


def write_aggregation_result(path: str | Path, result: AggregationResult) -> None:
    """Write one parseable aggregation artifact with a trailing newline."""
    Path(path).write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_training_history(path: str | Path, history) -> None:
    """Persist epoch-level losses required for optimization audits."""
    payload = {
        "train_loss": [float(value) for value in history.train_loss],
        "validation_loss": [float(value) for value in history.validation_loss],
        "best_epoch": int(history.best_epoch),
        "stopped_epoch": int(history.stopped_epoch),
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def build_model(
    kind: ModelKind,
    nodes: int,
    horizon: int,
    adjacency_nn: np.ndarray,
    config: TrainingConfig,
    *,
    graph_variant: GraphVariant = "observed",
):
    """Build a named backbone with graph use explicit in its configuration."""
    from model import DCRNNPredictor, GATPredictor, GraphWaveNetPredictor, PureLSTMPredictor

    if kind == "dcrnn":
        return DCRNNPredictor(nodes, hidden_dim=config.hidden_dim, output_dim=horizon, adj=adjacency_nn)
    if kind == "gwn":
        # Adaptive adjacency is disabled in primary topology controls. Otherwise
        # an unobserved learned graph can weaken observed/identity/shuffled tests.
        return GraphWaveNetPredictor(
            nodes, hidden_dim=config.hidden_dim, output_dim=horizon,
            adj=adjacency_nn, addaptadj=False,
            add_self_loops=graph_variant != "graph_off",
        )
    if kind == "adaptive_gwn":
        if graph_variant not in ("observed", "graph_off"):
            raise ValueError("adaptive_gwn supports only observed and graph_off contrasts")
        return GraphWaveNetPredictor(
            nodes, hidden_dim=config.hidden_dim, output_dim=horizon,
            adj=adjacency_nn, addaptadj=True,
            add_self_loops=graph_variant != "graph_off",
            disable_adaptive_output=graph_variant == "graph_off",
        )
    if kind == "graph_free_attention":
        if graph_variant != "graph_free":
            raise ValueError("graph_free_attention requires the graph_free variant")
        full_attention = np.ones((nodes, nodes), dtype=np.float32)
        return GATPredictor(nodes, hidden_dim=config.hidden_dim, output_dim=horizon, adj=full_attention)
    if kind == "temporal_lstm":
        return PureLSTMPredictor(nodes, hidden_dim=config.hidden_dim, output_dim=horizon)
    raise ValueError(f"unsupported model kind: {kind}")


def match_graph_free_temporal_capacity(
    reference_model_kind: ModelKind,
    nodes: int,
    horizon: int,
    adjacency_nn: np.ndarray,
    config: TrainingConfig,
    hidden_dim_candidates: tuple[int, ...] = tuple(range(4, 257)),
    max_relative_gap: float = .10,
):
    """Return a temporal config with parameter count nearest the graph backbone."""
    if reference_model_kind == "temporal_lstm":
        raise ValueError("reference model for graph-free matching must use a graph backbone")
    from capacity_matching import choose_parameter_matched_hidden_dim

    reference = build_model(reference_model_kind, nodes, horizon, adjacency_nn, config)
    match = choose_parameter_matched_hidden_dim(
        reference,
        lambda hidden_dim: build_model("temporal_lstm", nodes, horizon, adjacency_nn, replace(config, hidden_dim=hidden_dim)),
        hidden_dim_candidates,
    )
    if match.relative_gap > max_relative_gap:
        raise ValueError(f"no temporal baseline meets the parameter-match threshold: {match.relative_gap:.3f} > {max_relative_gap:.3f}")
    return replace(config, hidden_dim=match.selected_hidden_dim), match

def _predict(model, X: np.ndarray, adjacency_nn: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    import torch
    chosen = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    model = model.to(chosen).eval()
    adjacency = torch.as_tensor(adjacency_nn, dtype=torch.float32, device=chosen)
    output = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=chosen)
            output.append(model(batch, adjacency).cpu().numpy())
    return np.concatenate(output, axis=0)


def _denormalize(values: np.ndarray, prepared: PreparedSupport) -> np.ndarray:
    return prepared.scaler.inverse_transform(values)


def _nodewise_relative_mae(prediction: np.ndarray, target: np.ndarray, node_std: np.ndarray, node_weights: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    scale = np.maximum(np.asarray(node_std, dtype=np.float64), 1e-6)
    normalized_error = np.abs(prediction - target) / scale.reshape(1, 1, -1)
    return weighted_mae(normalized_error, np.zeros_like(normalized_error), node_weights, valid_mask)


def run_aggregation_condition(
    *,
    dataset: str,
    partition_id: str,
    training_seed: int,
    model_kind: ModelKind,
    graph_variant: GraphVariant,
    prepared: PreparedSupport,
    config: TrainingConfig,
    output_directory: str | Path,
    seasonal_period: int = 288,
    save_predictions: bool = False,
) -> AggregationResult:
    """Train one declared support-changing condition and write a resource audit."""

    set_seed(training_seed)
    variants = adjacency_variants(prepared.graph_normalized, shuffle_seed=training_seed)
    adjacency = variants[graph_variant]
    horizon = prepared.train.Y.shape[1]
    model = build_model(model_kind, prepared.support_count, horizon, adjacency, config)
    started = time.perf_counter()
    trained, history = train_masked_targets(
        model, prepared.train.X, prepared.train.Y, prepared.validation.X, prepared.validation.Y, adjacency,
        np.arange(prepared.support_count),
        target_observed_train=prepared.train.target_observed,
        target_observed_validation=prepared.validation.target_observed,
        lr=config.learning_rate, max_epochs=config.max_epochs, patience=config.patience,
        device=config.device, batch_size=config.batch_size,
    )
    train_seconds = time.perf_counter() - started
    prediction_norm = _predict(trained, prepared.test.X, adjacency, config.device, config.batch_size)
    prediction = _denormalize(prediction_norm, prepared)
    target = _denormalize(prepared.test.Y, prepared)
    persistence = _denormalize(last_value_forecast(prepared.test.X, target.shape[1]), prepared)
    historical = _denormalize(
        historical_mean_forecast(prepared.normalized_tn[:len(prepared.raw_train_tn)], len(prepared.test.X), target.shape[1]), prepared
    )
    seasonal = _denormalize(
        seasonal_naive_forecast(prepared.normalized_tn, prepared.test.target_start_indices, target.shape[1], seasonal_period), prepared
    )
    raw_equal = weighted_mae(prediction, target, valid_mask=prepared.test.target_observed)
    raw_weighted = weighted_mae(prediction, target, prepared.cluster_sizes, prepared.test.target_observed)
    persistence_equal = weighted_mae(persistence, target, valid_mask=prepared.test.target_observed)
    historical_equal = weighted_mae(historical, target, valid_mask=prepared.test.target_observed)
    seasonal_equal = weighted_mae(seasonal, target, valid_mask=prepared.test.target_observed)
    best_epoch = history.best_epoch
    profile = profile_forward_pass(trained, prepared.test.X[:min(len(prepared.test.X), config.batch_size)], adjacency, config.device)
    audit = RunAudit(
        dataset=dataset, support_id=f"k{prepared.support_count}", partition_id=partition_id,
        training_seed=training_seed, graph=graph_audit(adjacency), parameters=parameter_audit(trained),
        best_epoch=best_epoch, stopped_epoch=history.stopped_epoch,
        train_validation_gap=float(history.train_loss[best_epoch - 1] - history.validation_loss[best_epoch - 1]),
        train_wall_time_sec=train_seconds, profile=profile,
    )
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    stem = f"{dataset}_{partition_id}_{model_kind}_{graph_variant}_k{prepared.support_count}_seed{training_seed}"
    write_run_audit(output_directory / f"{stem}.audit.json", audit)
    write_training_history(output_directory / f"{stem}.history.json", history)
    result = AggregationResult(
        dataset=dataset, support_count=prepared.support_count, partition_id=partition_id,
        training_seed=training_seed, model_kind=model_kind, graph_variant=graph_variant,
        aggregation=prepared.aggregation, raw_mae_equal=raw_equal, raw_mae_size_weighted=raw_weighted,
        persistence_mae_equal=persistence_equal,
        historical_mean_mae_equal=historical_equal,
        seasonal_naive_mae_equal=seasonal_equal,
        persistence_relative_mae=persistence_relative_mae(raw_equal, persistence_equal),
        pooled_std_relative_mae=raw_equal / max(float(prepared.scales["pooled_std"]), 1e-6),
        pooled_iqr_relative_mae=raw_equal / max(float(prepared.scales["pooled_iqr"]), 1e-6),
        pooled_mad_relative_mae=raw_equal / max(float(prepared.scales["pooled_mad"]), 1e-6),
        pooled_q05_q95_relative_mae=raw_equal / max(float(prepared.scales["pooled_q05_q95"]), 1e-6),
        node_std_relative_mae=_nodewise_relative_mae(prediction, target, prepared.scales["node_std"], prepared.cluster_sizes, prepared.test.target_observed),
        node_iqr_relative_mae=_nodewise_relative_mae(prediction, target, prepared.scales["node_iqr"], prepared.cluster_sizes, prepared.test.target_observed),
        node_mad_relative_mae=_nodewise_relative_mae(prediction, target, prepared.scales["node_mad"], prepared.cluster_sizes, prepared.test.target_observed),
        node_q05_q95_relative_mae=_nodewise_relative_mae(prediction, target, prepared.scales["node_q05_q95"], prepared.cluster_sizes, prepared.test.target_observed),
        best_epoch=best_epoch, stopped_epoch=history.stopped_epoch, train_wall_time_sec=train_seconds,
    )
    write_aggregation_result(output_directory / f"{stem}.result.json", result)
    if save_predictions:
        np.savez_compressed(
            output_directory / f"{stem}.prediction.npz",
            prediction=prediction.astype(np.float32),
            target=target.astype(np.float32),
            persistence=persistence.astype(np.float32),
            target_observed=prepared.test.target_observed.astype(bool),
            target_start_indices=prepared.test.target_start_indices.astype(np.int64),
        )
    return result


def fixed_task_views(adjacency_nn: np.ndarray, target_nodes: np.ndarray, context_sizes: list[int]) -> dict[int, ContextView]:
    return graph_expanded_contexts(adjacency_nn, target_nodes, context_sizes)


def run_fixed_task_condition(
    *,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_validation: np.ndarray,
    Y_validation: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    full_adjacency_nn: np.ndarray,
    view: ContextView,
    model_kind: ModelKind,
    graph_variant: GraphVariant,
    config: TrainingConfig,
    training_seed: int,
    shuffle_seed: int = 0,
    target_observed_train: np.ndarray | None = None,
    target_observed_validation: np.ndarray | None = None,
    target_observed_test: np.ndarray | None = None,
    return_outputs: bool = False,
):
    """Train graph context while the supervised target remains fixed and observed."""
    # Every paired graph variant must start from the declared initialization and
    # data-order seed. Recording a seed without applying it invalidates pairing.
    set_seed(int(training_seed))
    X_train_c, Y_train_c, adjacency = restrict_context(X_train, Y_train, full_adjacency_nn, view)
    X_validation_c, Y_validation_c, _ = restrict_context(X_validation, Y_validation, full_adjacency_nn, view)
    X_test_c, Y_test_c, _ = restrict_context(X_test, Y_test, full_adjacency_nn, view)
    observed_train_c = None if target_observed_train is None else np.asarray(target_observed_train)[:, :, view.context_nodes]
    observed_validation_c = None if target_observed_validation is None else np.asarray(target_observed_validation)[:, :, view.context_nodes]
    observed_test_c = None if target_observed_test is None else np.asarray(target_observed_test)[:, :, view.context_nodes]
    # Keep the topology perturbation fixed across optimization seeds so that
    # paired seed variation does not also resample the shuffled graph.
    variant = (
        np.ones_like(adjacency)
        if model_kind == "graph_free_attention"
        else adjacency_variants(adjacency, shuffle_seed=shuffle_seed)[graph_variant]
    )
    model = build_model(
        model_kind, len(view.context_nodes), Y_train_c.shape[1], variant, config,
        graph_variant=graph_variant,
    )
    started = time.perf_counter()
    trained, history = train_masked_targets(
        model, X_train_c, Y_train_c, X_validation_c, Y_validation_c, variant, view.target_positions,
        target_observed_train=observed_train_c,
        target_observed_validation=observed_validation_c,
        lr=config.learning_rate, max_epochs=config.max_epochs, patience=config.patience,
        batch_size=config.batch_size, device=config.device,
    )
    train_seconds = time.perf_counter() - started
    prediction = _predict(trained, X_test_c, variant, config.device, config.batch_size)
    profile = profile_forward_pass(trained, X_test_c[:min(len(X_test_c), config.batch_size)], variant, config.device)
    result = {
        "resource_audit": {
            "graph": asdict(graph_audit(variant)),
            "parameters": parameter_audit(trained),
            "train_wall_time_sec": train_seconds,
            "profile": profile,
        },
        "context_nodes": int(len(view.context_nodes)),
        "target_positions": view.target_positions.tolist(),
        "graph_variant": graph_variant,
        "model_kind": model_kind,
        "fixed_target_mae": fixed_target_mae(prediction, Y_test_c, view.target_positions, observed_test_c),
        "best_epoch": history.best_epoch,
        "stopped_epoch": history.stopped_epoch,
    }
    if return_outputs:
        result["prediction_normalized"] = prediction
        result["target_normalized"] = Y_test_c
        result["target_observed"] = observed_test_c
        result["training_history"] = {
            "train_loss": [float(value) for value in history.train_loss],
            "validation_loss": [float(value) for value in history.validation_loss],
            "best_epoch": int(history.best_epoch),
            "stopped_epoch": int(history.stopped_epoch),
        }
    return result
