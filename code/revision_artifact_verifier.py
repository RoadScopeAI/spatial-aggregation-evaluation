"""Strict manifests and artifact verification for the AAAI revision controls."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np

from experiment_manifest import validate_primary_result


HIERARCHY_SEEDS = (0, 101, 202, 303, 404)
TRAINING_SEEDS = tuple(range(5))
FIXED_SEEDS = tuple(range(5))
GRAPH_VARIANTS = ("observed", "graph_off", "identity", "shuffled")
SPEED_CONTEXTS = {
    "METR-LA": (207, 160, 80, 40, 20),
    "PeMS-Bay": (325, 160, 80, 40, 20),
}
SPEED_SLUGS = {"METR-LA": "metr_la", "PeMS-Bay": "pems_bay"}
FLOW_SUPPORTS = (307, 160, 80, 40, 20)
COMMON_COARSE_SUPPORTS = (20, 40, 80, 160)


@dataclass(frozen=True)
class FixedTargetCell:
    dataset: str
    model_kind: str
    target_set_id: str
    training_seed: int
    context_nodes: int
    graph_variant: str

    @property
    def stem(self) -> str:
        return (
            f"{self.dataset}_fixed_target10_{self.target_set_id}_context{self.context_nodes}_"
            f"{self.model_kind}_{self.graph_variant}_seed{self.training_seed}"
        )


@dataclass(frozen=True)
class FlowCell:
    aggregation: str
    hierarchy_seed: int
    training_seed: int
    support_count: int

    @property
    def edge_weight_jitter(self) -> float:
        return 0.0 if self.hierarchy_seed == 0 else 0.03

    @property
    def partition_id(self) -> str:
        return f"nested_agglomerative_j{self.edge_weight_jitter:.3f}_h{self.hierarchy_seed}"

    @property
    def stem(self) -> str:
        return (
            f"PeMS04-Flow_{self.partition_id}_dcrnn_observed_"
            f"k{self.support_count}_seed{self.training_seed}"
        )


@dataclass(frozen=True)
class CommonSupportCell:
    dataset: str
    hierarchy_seed: int
    training_seed: int
    coarse_support_count: int

    @property
    def edge_weight_jitter(self) -> float:
        return 0.0 if self.hierarchy_seed == 0 else 0.03

    @property
    def fine_support_count(self) -> int:
        return max(SPEED_CONTEXTS[self.dataset])

    @property
    def partition_id(self) -> str:
        return f"nested_agglomerative_j{self.edge_weight_jitter:.3f}_h{self.hierarchy_seed}"

    @property
    def stem(self) -> str:
        return (
            f"{self.dataset}_{self.partition_id}_dcrnn_direct_k{self.coarse_support_count}_"
            f"fromfine{self.fine_support_count}_seed{self.training_seed}"
        )


def fixed_target_cells(target_set_count: int = 8) -> list[FixedTargetCell]:
    if target_set_count < 1:
        raise ValueError("target_set_count must be positive")
    return [
        FixedTargetCell(dataset, model, f"stratified_{set_index:02d}", seed, context, graph)
        for dataset, contexts in SPEED_CONTEXTS.items()
        for model in ("dcrnn", "gwn")
        for set_index in range(target_set_count)
        for seed in FIXED_SEEDS
        for context in contexts
        for graph in GRAPH_VARIANTS
    ]


def flow_cells() -> list[FlowCell]:
    return [
        FlowCell(aggregation, hierarchy_seed, seed, support)
        for aggregation in ("sum", "mean")
        for hierarchy_seed in HIERARCHY_SEEDS
        for seed in TRAINING_SEEDS
        for support in FLOW_SUPPORTS
    ]


def common_support_cells() -> list[CommonSupportCell]:
    return [
        CommonSupportCell(dataset, hierarchy_seed, seed, support)
        for dataset in SPEED_CONTEXTS
        for hierarchy_seed in HIERARCHY_SEEDS[:3]
        for seed in TRAINING_SEEDS
        for support in COMMON_COARSE_SUPPORTS
    ]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _fixed_paths(root: Path, cell: FixedTargetCell) -> tuple[Path, ...]:
    directory = root / f"revision_fixed_target_{SPEED_SLUGS[cell.dataset]}_{cell.model_kind}"
    return tuple(directory / f"{cell.stem}.{suffix}.json" for suffix in ("result", "history", "audit"))


def _flow_paths(root: Path, cell: FlowCell) -> tuple[Path, ...]:
    directory = root / f"verified_pems04_flow_{cell.aggregation}"
    return tuple(directory / f"{cell.stem}.{suffix}.json" for suffix in ("result", "history", "audit"))


def _common_paths(root: Path, cell: CommonSupportCell) -> tuple[Path, ...]:
    directory = root / f"common_support_{SPEED_SLUGS[cell.dataset]}_dcrnn"
    fine_stem = (
        f"{cell.dataset}_{cell.partition_id}_dcrnn_fine{cell.fine_support_count}_"
        f"seed{cell.training_seed}"
    )
    return (
        directory / f"{cell.stem}.common_support.result.json",
        directory / f"{cell.stem}.direct.history.json",
        directory / f"{cell.stem}.direct.audit.json",
        directory / f"{fine_stem}.history.json",
        directory / f"{fine_stem}.audit.json",
    )


def _validate_fixed(payload: dict, cell: FixedTargetCell) -> None:
    expected = {
        "dataset": cell.dataset,
        "model_kind": cell.model_kind,
        "target_set_id": cell.target_set_id,
        "training_seed": cell.training_seed,
        "context_nodes": cell.context_nodes,
        "graph_variant": cell.graph_variant,
        "aggregation": "none_fixed_fine_target",
        "seed_control_protocol": "explicit_v1",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{key}={payload.get(key)!r}, expected {value!r}")
    targets = payload.get("target_node_ids")
    if not isinstance(targets, list) or len(targets) != 10 or len(set(targets)) != 10:
        raise ValueError("target_node_ids must contain ten unique nodes")
    context_nodes = payload.get("context_node_ids")
    if (
        not isinstance(context_nodes, list)
        or len(context_nodes) != cell.context_nodes
        or len(set(context_nodes)) != cell.context_nodes
        or not set(targets).issubset(context_nodes)
    ):
        raise ValueError("context_node_ids must be unique, match context_nodes, and contain every target")
    fixed_mae = float(payload.get("fixed_target_raw_mae_mph", float("nan")))
    if not np.isfinite(fixed_mae) or fixed_mae <= 0:
        raise ValueError("fixed_target_raw_mae_mph must be positive and finite")
    if int(payload.get("best_epoch", -1)) < 0 or int(payload.get("stopped_epoch", -1)) < 0:
        raise ValueError("fixed-target best_epoch and stopped_epoch are required")


def _validate_flow(payload: dict, cell: FlowCell) -> None:
    expected = {
        "dataset": "PeMS04-Flow",
        "model_kind": "dcrnn",
        "partition_id": cell.partition_id,
        "training_seed": cell.training_seed,
        "support_count": cell.support_count,
        "graph_variant": "observed",
        "aggregation": cell.aggregation,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{key}={payload.get(key)!r}, expected {value!r}")
    validate_primary_result(payload)
    if payload.get("source_feature") != "detector_flow" or payload.get("source_feature_index") != 0:
        raise ValueError("flow result lacks the declared detector-flow source channel")
    if payload.get("zero_policy") != "preserve_zero; no separate missing sentinel in release":
        raise ValueError("flow result lacks the declared preserve-zero policy")
    expected_semantics = {
        "sum": {
            "target": "sum of source-reported detector flows within each support cell",
            "boundary": "detector-total only; not a deduplicated regional inflow or conservation claim",
        },
        "mean": {
            "target": "unweighted mean of source-reported detector flows within each support cell",
            "boundary": "mean detector-flow intensity; not a regional total",
        },
    }[cell.aggregation]
    if payload.get("flow_target_semantics") != expected_semantics:
        raise ValueError("flow result lacks the declared target semantics and interpretation boundary")
    robust = [
        float(payload.get(name, float("nan")))
        for name in (
            "pooled_std_relative_mae", "pooled_iqr_relative_mae",
            "pooled_mad_relative_mae", "pooled_q05_q95_relative_mae",
        )
    ]
    if not all(np.isfinite(value) and value > 0 for value in robust):
        raise ValueError("flow result lacks positive observed-training pooled-scale metrics")
    expected_protocol = {
        "aggregation_space": "raw_source_units_before_scaling",
        "normalization_order": "aggregate_then_fit_train_scaler",
        "scaler_fit": "support_specific_training_split_only",
        "evaluation_space": "raw_source_units_after_inverse_transform",
    }
    if payload.get("support_preparation_protocol") != expected_protocol:
        raise ValueError("flow result lacks the declared aggregate-before-training-scaler protocol")


def _validate_common(payload: dict, cell: CommonSupportCell) -> None:
    expected = {
        "dataset": cell.dataset,
        "model_kind": "dcrnn",
        "partition_id": cell.partition_id,
        "training_seed": cell.training_seed,
        "fine_support_count": cell.fine_support_count,
        "coarse_support_count": cell.coarse_support_count,
        "aggregation": "mean",
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"{key}={payload.get(key)!r}, expected {value!r}")
    if float(payload.get("fine_projection_target_max_abs_difference", float("inf"))) > 1e-4:
        raise ValueError("common-support target alignment exceeds 1e-4")
    required = (
        "direct_coarse_mae_equal", "direct_coarse_mae_size_weighted",
        "fine_then_project_mae_equal", "fine_then_project_mae_size_weighted",
    )
    values = [float(payload.get(name, float("nan"))) for name in required]
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError("common-support paired MAEs must be positive and finite")
    difference = float(payload.get("direct_minus_fine_project_equal", float("nan")))
    if not np.isfinite(difference):
        raise ValueError("common-support paired difference must be finite")
    if not np.isclose(difference, values[0] - values[2], atol=1e-8, rtol=1e-7):
        raise ValueError("common-support paired difference is inconsistent with component MAEs")
    if payload.get("comparison_target_semantics") != "identical_direct_coarse_raw_unit_target":
        raise ValueError("common-support result lacks identical raw-unit target semantics")
    if payload.get("comparison_mask_semantics") != "identical_direct_coarse_all_contributors_observed_mask":
        raise ValueError("common-support result lacks identical observed-mask semantics")
    if payload.get("reported_weightings") != ["equal_coarse_cell", "fine_sensor_count"]:
        raise ValueError("common-support result lacks both declared reporting weights")
    if int(payload.get("test_window_count", 0)) <= 0 or int(payload.get("observed_target_count", 0)) <= 0:
        raise ValueError("common-support result lacks positive evaluation counts")


def _validate_history(payload: dict) -> None:
    best_epoch = int(payload.get("best_epoch", -1))
    stopped_epoch = int(payload.get("stopped_epoch", -1))
    if best_epoch < 0 or stopped_epoch < 0:
        raise ValueError("training history lacks valid best/stopped epochs")
    train_loss = payload.get("train_loss")
    validation_loss = payload.get("validation_loss")
    if not isinstance(train_loss, list) or not isinstance(validation_loss, list):
        raise ValueError("training history lacks epoch losses")
    if not train_loss or len(train_loss) != len(validation_loss):
        raise ValueError("training history losses must be nonempty and aligned")
    losses = np.asarray([train_loss, validation_loss], dtype=float)
    if not np.isfinite(losses).all():
        raise ValueError("training history contains nonfinite epoch losses")
    if not (1 <= best_epoch <= stopped_epoch == len(train_loss)):
        raise ValueError("training history epochs are inconsistent with saved losses")


def _validate_resource_sidecar(payload: dict) -> None:
    parameters = payload.get("parameters", {})
    graph = payload.get("graph", {})
    profile = payload.get("profile", {})
    if int(parameters.get("total_trainable_parameters", 0)) <= 0:
        raise ValueError("resource audit lacks positive parameter count")
    if int(graph.get("nodes", 0)) <= 0 or int(graph.get("largest_component_diameter", -1)) < 0:
        raise ValueError("resource audit lacks graph nodes/diameter")
    if float(payload.get("train_wall_time_sec", -1.0)) < 0:
        raise ValueError("resource audit lacks training wall time")
    if int(profile.get("profile_batch_size", 0)) <= 0:
        raise ValueError("resource audit lacks forward profile")
    required_nonnegative = (
        (parameters, "explicit_node_dependent_parameters"),
        (graph, "density_without_diagonal"),
        (graph, "mean_nonzero_degree"),
        (profile, "forward_wall_time_sec"),
        (profile, "peak_cuda_memory_bytes"),
    )
    for container, key in required_nonnegative:
        value = float(container.get(key, float("nan")))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"resource audit lacks finite nonnegative {key}")
    density = float(graph["density_without_diagonal"])
    if density > 1:
        raise ValueError("resource audit graph density exceeds one")
    forward_flops = float(profile.get("forward_flops", float("nan")))
    if not np.isfinite(forward_flops) or forward_flops <= 0:
        raise ValueError("resource audit lacks positive finite forward_flops")
    train_wall_time = float(payload.get("train_wall_time_sec", float("nan")))
    if not np.isfinite(train_wall_time):
        raise ValueError("resource audit training wall time is nonfinite")


def _validate_training_sidecars(result: dict, history: dict, audit: dict) -> None:
    _validate_history(history)
    _validate_resource_sidecar(audit)
    for key in ("best_epoch", "stopped_epoch"):
        expected = int(result.get(key, -1))
        if expected < 0 or int(history.get(key, -2)) != expected or int(audit.get(key, -2)) != expected:
            raise ValueError(f"{key} is inconsistent across result/history/audit")


def _fixed_target_manifest(root: Path, dataset: str) -> dict[str, list[int]]:
    path = root / "revision_manifests" / f"{SPEED_SLUGS[dataset]}_target_sets.json"
    payload = _load(path)
    if payload.get("dataset") != dataset:
        raise ValueError(f"target manifest dataset mismatch in {path}")
    target_sets = payload.get("target_sets")
    if not isinstance(target_sets, list):
        raise ValueError(f"target manifest lacks target_sets in {path}")
    mapping = {}
    for item in target_sets:
        target_set_id = str(item.get("target_set_id", ""))
        nodes = item.get("node_indices")
        if not target_set_id or not isinstance(nodes, list) or len(nodes) != 10 or len(set(nodes)) != 10:
            raise ValueError(f"invalid target-set entry in {path}")
        if target_set_id in mapping:
            raise ValueError(f"duplicate target_set_id={target_set_id} in {path}")
        mapping[target_set_id] = [int(node) for node in nodes]
    return mapping


def verify_family(
    family: str, root: Path, cells: Iterable[object],
) -> dict:
    path_builder = {"fixed": _fixed_paths, "flow": _flow_paths, "common": _common_paths}[family]
    validator = {"fixed": _validate_fixed, "flow": _validate_flow, "common": _validate_common}[family]
    cells = list(cells)
    expected_paths = [(cell, path_builder(root, cell)) for cell in cells]
    directories = {path.parent for _, paths in expected_paths for path in paths}
    existing_sizes = {
        path: path.stat().st_size
        for directory in directories if directory.is_dir()
        for path in directory.glob("*.json")
    }
    expected_path_set = {path for _, paths in expected_paths for path in paths}
    unexpected = sorted(
        str(path) for path in existing_sizes
        if path not in expected_path_set
        and path.name.endswith((".result.json", ".history.json", ".audit.json"))
    )
    target_manifests = {}
    if family == "fixed":
        for dataset in {cell.dataset for cell in cells}:
            target_manifests[dataset] = _fixed_target_manifest(root, dataset)
    missing, malformed, complete = [], [], []
    for cell, paths in expected_paths:
        absent = [str(path) for path in paths if existing_sizes.get(path, 0) == 0]
        if absent:
            missing.append({"cell": asdict(cell), "missing_paths": absent})
            continue
        try:
            payload = _load(paths[0])
            sidecars = [_load(sidecar) for sidecar in paths[1:]]
            validator(payload, cell)
            if family in ("fixed", "flow"):
                _validate_training_sidecars(payload, sidecars[0], sidecars[1])
            if family == "fixed":
                expected_targets = target_manifests[cell.dataset].get(cell.target_set_id)
                if expected_targets is None or [int(node) for node in payload["target_node_ids"]] != expected_targets:
                    raise ValueError("target_node_ids do not match the pre-registered target manifest")
            elif family == "common":
                _validate_history(sidecars[0])
                _validate_resource_sidecar(sidecars[1])
                _validate_history(sidecars[2])
                _validate_resource_sidecar(sidecars[3])
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            malformed.append({"cell": asdict(cell), "path": str(paths[0]), "error": str(exc)})
            continue
        complete.append(asdict(cell))
    expected_count = len(complete) + len(missing) + len(malformed)
    return {
        "family": family,
        "expected_cells": expected_count,
        "complete_cells": len(complete),
        "missing_count": len(missing),
        "malformed_count": len(malformed),
        "unexpected_count": len(unexpected),
        "valid": not missing and not malformed and not unexpected,
        "complete": complete,
        "missing": missing,
        "malformed": malformed,
        "unexpected": unexpected,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--family", choices=("fixed", "flow", "common", "all"), default="all")
    parser.add_argument("--target-set-count", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    families = {
        "fixed": fixed_target_cells(args.target_set_count),
        "flow": flow_cells(),
        "common": common_support_cells(),
    }
    selected = families if args.family == "all" else {args.family: families[args.family]}
    reports = {name: verify_family(name, args.results_root, cells) for name, cells in selected.items()}
    report = {
        "results_root": str(args.results_root),
        "valid": all(item["valid"] for item in reports.values()),
        "families": reports,
    }
    full_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(full_text, encoding="utf-8")
    displayed = report
    if args.summary_only:
        displayed = {
            "valid": report["valid"],
            "families": {
                name: {key: item[key] for key in (
                    "expected_cells", "complete_cells", "missing_count",
                    "malformed_count", "unexpected_count", "valid",
                )}
                for name, item in reports.items()
            },
        }
    print(json.dumps(displayed, indent=2, sort_keys=True))
    if not report["valid"] and not args.allow_missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
