"""Backfill topology diameter in verified primary speed audit sidecars.

The operation regenerates each declared nested support graph from the
hash-verified source graph.  Existing topology fields must match before the
largest-component diameter is added; no model outputs are modified.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import pickle
import re
import warnings

import numpy as np

from clean_support_pipeline import support_graph, symmetric_normalize
from experiment_manifest import HIERARCHIES, SUPPORTS
from hierarchical_inference import nested_agglomerative_supports
from resource_audit import GraphAudit, graph_audit
from verified_data import load_verified_registry_entry


PARTITION_PATTERN = re.compile(r"^nested_agglomerative_j(?P<jitter>[0-9.]+)_h(?P<seed>[0-9]+)$")
DIRECTORIES = {
    ("METR-LA", "dcrnn"): "formal_aggregation_metr_la_dcrnn",
    ("METR-LA", "gwn"): "formal_aggregation_metr_la_gwn",
    ("PeMS-Bay", "dcrnn"): "formal_aggregation_pems_bay_dcrnn",
    ("PeMS-Bay", "gwn"): "formal_aggregation_pems_bay_gwn",
}


def merge_verified_graph_audit(payload: dict, regenerated: GraphAudit) -> tuple[dict, bool]:
    graph = payload.get("graph")
    if not isinstance(graph, dict):
        raise ValueError("audit sidecar has no graph object")
    regenerated_dict = asdict(regenerated)
    exact_fields = ("nodes", "nonzero_edges", "connected_components")
    numeric_fields = ("density_without_diagonal", "mean_weighted_degree", "mean_nonzero_degree")
    for field in exact_fields:
        if int(graph.get(field, -999)) != int(regenerated_dict[field]):
            raise ValueError(f"regenerated graph mismatch for {field}")
    for field in numeric_fields:
        if not np.isclose(float(graph.get(field, np.nan)), float(regenerated_dict[field]), rtol=1e-7, atol=1e-9):
            raise ValueError(f"regenerated graph mismatch for {field}")
    diameter = int(regenerated.largest_component_diameter)
    if "largest_component_diameter" in graph:
        if int(graph["largest_component_diameter"]) != diameter:
            raise ValueError("existing largest-component diameter disagrees with regeneration")
        return payload, False
    updated = json.loads(json.dumps(payload))
    updated["graph"]["largest_component_diameter"] = diameter
    return updated, True


def _load_source_adjacency(registry: Path, dataset: str) -> np.ndarray:
    _, entry = load_verified_registry_entry(registry, dataset)
    with Path(entry["graph_path"]).open("rb") as handle:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=np.exceptions.VisibleDeprecationWarning)
            _, _, adjacency = pickle.load(handle, encoding="latin1")
    adjacency = np.asarray(adjacency, dtype=np.float64)
    expected_nodes = max(SUPPORTS[dataset])
    if adjacency.shape != (expected_nodes, expected_nodes):
        raise ValueError(f"{dataset} source graph shape {adjacency.shape} != {(expected_nodes, expected_nodes)}")
    return adjacency


def regenerated_graphs(registry: Path) -> dict[tuple[str, str, int], GraphAudit]:
    output = {}
    for dataset, supports in SUPPORTS.items():
        adjacency = _load_source_adjacency(registry, dataset)
        for hierarchy_seed, jitter in HIERARCHIES:
            hierarchy = nested_agglomerative_supports(
                adjacency, supports, random_seed=hierarchy_seed, edge_weight_jitter=jitter,
            )
            partition = f"nested_agglomerative_j{jitter:.3f}_h{hierarchy_seed}"
            for support in supports:
                raw_graph = support_graph(adjacency, hierarchy[support])
                output[(dataset, partition, support)] = graph_audit(symmetric_normalize(raw_graph))
    return output


def backfill(results_root: Path, registry: Path, *, write: bool = False) -> dict:
    graph_lookup = regenerated_graphs(registry)
    modified, already_complete, examined = [], [], []
    for (dataset, model), directory_name in DIRECTORIES.items():
        directory = results_root / directory_name
        for audit_path in sorted(directory.glob("*.audit.json")):
            result_path = audit_path.with_name(audit_path.name.replace(".audit.json", ".result.json"))
            if not result_path.is_file():
                continue
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if result.get("dataset") != dataset or result.get("model_kind") != model:
                continue
            partition = str(result["partition_id"])
            if PARTITION_PATTERN.match(partition) is None:
                continue
            key = (dataset, partition, int(result["support_count"]))
            if key not in graph_lookup:
                raise ValueError(f"undeclared support graph key: {key}")
            payload = json.loads(audit_path.read_text(encoding="utf-8"))
            updated, changed = merge_verified_graph_audit(payload, graph_lookup[key])
            examined.append(str(audit_path.relative_to(results_root)))
            if changed:
                modified.append(str(audit_path.relative_to(results_root)))
                if write:
                    temporary = audit_path.with_suffix(audit_path.suffix + ".tmp")
                    temporary.write_text(json.dumps(updated, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                    temporary.replace(audit_path)
            else:
                already_complete.append(str(audit_path.relative_to(results_root)))
    return {
        "audit_type": "verified_primary_graph_diameter_backfill",
        "write": write,
        "examined_count": len(examined),
        "modified_count": len(modified),
        "already_complete_count": len(already_complete),
        "modified": modified,
        "already_complete": already_complete,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = backfill(args.results_root, args.registry, write=args.write)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if not isinstance(value, list)}, indent=2))


if __name__ == "__main__":
    main()
