"""Generate pre-registered fixed-target manifests from verified speed data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_clean_verified_speed import load_verified_speed_and_graph
from target_set_design import manifest_payload, stratified_target_sets
from verified_data import load_verified_registry_entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default="primary_dataset_registry.json")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n-sets", type=int, default=8)
    parser.add_argument("--target-count", type=int, default=10)
    parser.add_argument("--design-seed", type=int, default=1701)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    provenance, entry = load_verified_registry_entry(args.registry, args.dataset)
    series, adjacency = load_verified_speed_and_graph(provenance, entry)
    train = np.asarray(series.values_tn[:int(.70 * len(series.values_tn))], dtype=np.float64)
    sets = stratified_target_sets(
        adjacency, train, n_sets=args.n_sets, target_count=args.target_count,
        random_seed=args.design_seed,
    )
    payload = manifest_payload(args.dataset, sets, design_seed=args.design_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": args.dataset, "target_sets": len(sets), "output": str(args.output)}))


if __name__ == "__main__":
    main()
