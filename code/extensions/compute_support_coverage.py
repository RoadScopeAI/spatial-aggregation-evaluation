"""Reconstruct complete-case coverage from hash-locked public speed data."""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
OUTPUT = Path(os.environ.get("GNN_COVERAGE_OUTPUT", ROOT / "artifacts" / "extensions" / "support_coverage.csv"))
sys.path.insert(0, str(CODE))

from clean_support_pipeline import target_operator  # noqa: E402
from hierarchical_inference import nested_agglomerative_supports  # noqa: E402
from run_clean_verified_speed import load_verified_speed_and_graph  # noqa: E402
from verified_data import load_verified_registry_entry  # noqa: E402


SUPPORTS = (20, 40, 80, 160)
HIERARCHIES = ((0, 0.0), (101, 0.03), (202, 0.03), (303, 0.03), (404, 0.03))
LOOKBACK = 12
HORIZON = 3


def coverage_rows(observed: np.ndarray, labels: np.ndarray) -> list[dict]:
    operator = target_operator(labels, "mean")
    contributing = operator != 0
    target_observed = (
        observed.astype(np.int16) @ contributing.T.astype(np.int16)
    ) == contributing.sum(axis=1)[None, :]
    n_times = len(observed)
    train_end = int(0.70 * n_times)
    validation_end = int(0.80 * n_times)
    groups = {"train_windows": [], "validation_windows": [], "test_windows": []}
    for start in range(n_times - LOOKBACK - HORIZON + 1):
        target_start = start + LOOKBACK
        target_end = target_start + HORIZON
        if target_end <= train_end:
            group = "train_windows"
        elif start >= train_end and target_end <= validation_end:
            group = "validation_windows"
        elif start >= validation_end:
            group = "test_windows"
        else:
            continue
        groups[group].append(target_observed[target_start:target_end])
    rows = []
    for split, masks in groups.items():
        mask = np.stack(masks)
        rows.append({
            "split": split,
            "window_count": len(masks),
            "valid_records": int(mask.sum()),
            "total_records": int(mask.size),
            "coverage": float(mask.mean()),
        })
    train_mask = target_observed[:train_end]
    rows.append({
        "split": "train_timepoints",
        "window_count": "",
        "valid_records": int(train_mask.sum()),
        "total_records": int(train_mask.size),
        "coverage": float(train_mask.mean()),
    })
    return rows


def main() -> None:
    registry_path = CODE / "primary_dataset_registry.json"
    output_rows = []
    for dataset in ("METR-LA", "PeMS-Bay"):
        provenance, entry = load_verified_registry_entry(registry_path, dataset)
        series, adjacency = load_verified_speed_and_graph(provenance, entry)
        observed = np.isfinite(series.values_tn)
        for hierarchy_seed, jitter in HIERARCHIES:
            hierarchy = nested_agglomerative_supports(
                adjacency,
                [*SUPPORTS, adjacency.shape[0]],
                random_seed=hierarchy_seed,
                edge_weight_jitter=jitter,
            )
            for support, labels in hierarchy.items():
                for row in coverage_rows(observed, labels):
                    output_rows.append({
                        "dataset": dataset,
                        "partition_id": f"nested_agglomerative_j{jitter:.3f}_h{hierarchy_seed}",
                        "hierarchy_seed": hierarchy_seed,
                        "edge_weight_jitter": jitter,
                        "support_count": support,
                        **row,
                    })
            print(f"completed {dataset} hierarchy {hierarchy_seed}", flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    print(f"wrote {len(output_rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
