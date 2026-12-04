"""Summarize support-dependent resource and optimization audits.

The output is descriptive.  It records quantities that change together with
resolution instead of treating a shared training harness as evidence that
model parameterization, topology, or optimization difficulty are fixed.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from result_collection import filter_records, load_result_records


_FIELDS = {
    "total_trainable_parameters": ("parameters", "total_trainable_parameters"),
    "explicit_node_dependent_parameters": ("parameters", "explicit_node_dependent_parameters"),
    "forward_flops": ("profile", "forward_flops"),
    "forward_wall_time_sec": ("profile", "forward_wall_time_sec"),
    "peak_cuda_memory_bytes": ("profile", "peak_cuda_memory_bytes"),
    "graph_density_without_diagonal": ("graph", "density_without_diagonal"),
    "graph_mean_nonzero_degree": ("graph", "mean_nonzero_degree"),
    "graph_largest_component_diameter": ("graph", "largest_component_diameter"),
    "best_epoch": ("best_epoch",),
    "stopped_epoch": ("stopped_epoch",),
    "train_wall_time_sec": ("train_wall_time_sec",),
    "train_validation_gap": ("train_validation_gap",),
}


def _read_path(payload: dict, path: tuple[str, ...]) -> float | None:
    value = payload
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return float(value)


def _summary(values: list[float]) -> dict:
    series = np.asarray(values, dtype=float)
    return {
        "n": int(series.size),
        "mean": float(series.mean()),
        "std": float(series.std(ddof=1)) if series.size > 1 else 0.0,
        "minimum": float(series.min()),
        "maximum": float(series.max()),
    }


def summarize_resource_audit(
    results_dir: str | Path, *, model: str, graph: str = "observed",
    allowed_run_keys: set[tuple[str, int, int]] | None = None,
) -> dict:
    root = Path(results_dir)
    records = filter_records(load_result_records(root), model_kind=model, graph_variant=graph)
    if allowed_run_keys is not None:
        records = [
            record for record in records
            if (str(record["partition_id"]), int(record["training_seed"]), int(record["support_count"]))
            in allowed_run_keys
        ]
        observed_keys = {
            (str(record["partition_id"]), int(record["training_seed"]), int(record["support_count"]))
            for record in records
        }
        if observed_keys != allowed_run_keys:
            missing = sorted(allowed_run_keys - observed_keys)
            raise ValueError(f"resource audit is missing manifest cells: {missing[:10]}")
    if not records:
        raise ValueError(f"no {model}/{graph} result records found in {root}")
    grouped: dict[int, list[dict]] = defaultdict(list)
    for result in records:
        stem = Path(result["_path"]).name.removesuffix(".result.json")
        audit_path = root / f"{stem}.audit.json"
        if not audit_path.is_file():
            raise ValueError(f"missing audit sidecar {audit_path}")
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if audit.get("support_id") != f"k{result['support_count']}":
            raise ValueError(f"support mismatch in {audit_path}")
        merged = {"result": result, "audit": audit}
        grouped[int(result["support_count"])].append(merged)

    by_support = {}
    for support, rows in sorted(grouped.items()):
        audit_fields = {}
        for name, path in _FIELDS.items():
            values = [value for row in rows if (value := _read_path(row["audit"], path)) is not None]
            audit_fields[name] = _summary(values) if values else {"n": 0, "status": "not_recorded"}
        by_support[str(support)] = {
            "run_count": len(rows),
            "audit": audit_fields,
            "errors": {
                "raw_mae_equal": _summary([float(row["result"]["raw_mae_equal"]) for row in rows]),
                "persistence_relative_mae": _summary([float(row["result"]["persistence_relative_mae"]) for row in rows]),
            },
        }
    return {
        "analysis_type": "descriptive_support_resource_and_optimization_audit",
        "warning": (
            "A shared harness fixes declared hyperparameters, not parameter count, graph density, "
            "compute, convergence behavior, or effective optimization difficulty across supports."
        ),
        "model": model,
        "graph_variant": graph,
        "source_result_count": len(records),
        "support_audit": by_support,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("dcrnn", "gwn", "temporal_lstm"), required=True)
    parser.add_argument("--graph", default="observed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = summarize_resource_audit(args.results_dir, model=args.model, graph=args.graph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
