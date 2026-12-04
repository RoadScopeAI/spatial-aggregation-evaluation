"""Audit pre-registered fixed-target manifests and quantify set overlap."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


BIN_FIELDS = ("degree_bins", "variability_bins", "graph_sector_bins")


def audit_manifest(
    path: Path,
    *,
    report_path: str | None = None,
    minimum_sets: int = 5,
    target_count: int = 10,
    minimum_unique_nodes: int = 50,
    maximum_pairwise_intersection: int = 3,
    maximum_node_reuse: int = 4,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    sets = payload.get("target_sets", [])
    errors = []
    if len(sets) < minimum_sets:
        errors.append(f"only {len(sets)} target sets; require at least {minimum_sets}")
    identifiers = [item.get("target_set_id") for item in sets]
    signatures = [tuple(item.get("node_indices", [])) for item in sets]
    if len(identifiers) != len(set(identifiers)):
        errors.append("target_set_id values are not unique")
    if len(signatures) != len(set(signatures)):
        errors.append("node-set signatures are not unique")
    coverage = {}
    for item in sets:
        set_id = item.get("target_set_id", "<missing>")
        nodes = item.get("node_indices", [])
        if len(nodes) != target_count or len(set(nodes)) != target_count:
            errors.append(f"{set_id} does not contain {target_count} unique nodes")
        coverage[set_id] = {}
        for field in BIN_FIELDS:
            bins = item.get(field, [])
            observed = sorted(set(bins))
            coverage[set_id][field] = observed
            if len(bins) != target_count:
                errors.append(f"{set_id} {field} length does not match targets")
            if observed != [0, 1, 2]:
                errors.append(f"{set_id} {field} does not cover all tertiles: {observed}")
    jaccard = []
    intersections = []
    for left_index, left in enumerate(signatures):
        for right in signatures[left_index + 1:]:
            intersection = len(set(left) & set(right))
            union = len(set(left) | set(right))
            intersections.append(intersection)
            jaccard.append(intersection / union if union else 1.0)
    node_frequency = Counter(node for signature in signatures for node in signature)
    unique_node_count = len(node_frequency)
    max_node_frequency = max(node_frequency.values(), default=0)
    global_bin_counts = {
        field: {
            str(bin_index): sum(item.get(field, []).count(bin_index) for item in sets)
            for bin_index in (0, 1, 2)
        }
        for field in BIN_FIELDS
    }
    if unique_node_count < minimum_unique_nodes:
        errors.append(
            f"only {unique_node_count} unique target nodes; require at least {minimum_unique_nodes}"
        )
    if intersections and max(intersections) > maximum_pairwise_intersection:
        errors.append(
            f"pairwise target-set intersection exceeds {maximum_pairwise_intersection}: {max(intersections)}"
        )
    if max_node_frequency > maximum_node_reuse:
        errors.append(
            f"a target node is reused {max_node_frequency} times; allow at most {maximum_node_reuse}"
        )
    return {
        "path": report_path or path.name,
        "dataset": payload.get("dataset"),
        "design": payload.get("design"),
        "target_set_count": len(sets),
        "target_count_per_set": target_count,
        "unique_target_set_count": len(set(signatures)),
        "unique_target_node_count": unique_node_count,
        "target_assignment_count": int(sum(node_frequency.values())),
        "reused_target_node_count": int(sum(count > 1 for count in node_frequency.values())),
        "maximum_target_node_reuse": int(max_node_frequency),
        "node_frequency": {str(node): int(count) for node, count in sorted(node_frequency.items())},
        "global_bin_counts": global_bin_counts,
        "design_thresholds": {
            "minimum_unique_nodes": minimum_unique_nodes,
            "maximum_pairwise_intersection": maximum_pairwise_intersection,
            "maximum_node_reuse": maximum_node_reuse,
        },
        "coverage": coverage,
        "pairwise_overlap": {
            "pair_count": len(jaccard),
            "intersection_mean": float(np.mean(intersections)) if intersections else 0.0,
            "intersection_max": int(max(intersections)) if intersections else 0,
            "jaccard_mean": float(np.mean(jaccard)) if jaccard else 0.0,
            "jaccard_max": float(max(jaccard)) if jaccard else 0.0,
        },
        "errors": errors,
        "valid": not errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--minimum-sets", type=int, default=5)
    parser.add_argument("--target-count", type=int, default=10)
    parser.add_argument("--minimum-unique-nodes", type=int, default=50)
    parser.add_argument("--maximum-pairwise-intersection", type=int, default=3)
    parser.add_argument("--maximum-node-reuse", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [
audit_manifest(
            path,
            report_path=path.name,
            minimum_sets=args.minimum_sets,
            target_count=args.target_count,
            minimum_unique_nodes=args.minimum_unique_nodes,
            maximum_pairwise_intersection=args.maximum_pairwise_intersection,
            maximum_node_reuse=args.maximum_node_reuse,
        )
        for path in args.manifest
    ]
    payload = {"valid": all(report["valid"] for report in reports), "manifests": reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
